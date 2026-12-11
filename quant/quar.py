"""QuAR-style late-layer channel correction for CLIP ViT-B/32 (evaluation forward only, no retraining).

Moved from Section 4.5 (Exp 2-late / Exp 2-late-FP) of input_shift_test.ipynb / colab_input_shift_test.ipynb.
Sites are keyed by the W3A3 quantizer name in both kinds (the FP32 site that sees the same activation uses the same key).

- local sites (lag): correct with the pre-update mean / second moment, then update
- global site `visual.projection_input_quantizer` (FP32: ln_post output; inclusive): update mean/std first, then correct
- every stream starts from the source statistics as one pseudo-batch (bc=1) and averages each batch with 1/(bc+1)
  (estimator='cumulative', default); estimator='ema' uses the same source start and order with a fixed alpha=0.1
- channel counts are read from each site's last dimension during source collection (CORP may prune the MLP hidden size)
"""
import math
from collections import Counter

import torch
from torch import nn

from quant.activation_quant import AffineActivationQuantizer

LATE_BLOCKS = (8, 9, 10, 11)
LATE_LOCAL_Q = [f'visual.transformer.resblocks.{b}.{site}' for b in LATE_BLOCKS
                for site in ('attn.qkv_input_quantizer', 'attn.projection_input_quantizer', 'mlp.c_fc.input_quantizer', 'mlp.c_proj.input_quantizer')]
LATE_GLOBAL_Q = 'visual.projection_input_quantizer'
LATE_Q = LATE_LOCAL_Q + [LATE_GLOBAL_Q]
LATE_FP = [name for name in LATE_Q if not name.endswith('attn.projection_input_quantizer')]  # out_proj input is not hookable in FP32
LATE_FP_EXCLUDED = [name for name in LATE_Q if name not in LATE_FP]
KINDS = ('w3a3', 'fp32')
ESTIMATORS = ('cumulative', 'ema')
EMA_ALPHA = 0.1


def expect(condition, message):
    if not condition:
        raise ValueError(message)


expect(len(LATE_Q) == 17 and len(set(LATE_Q)) == 17, 'Expected the 17 Exp 2-late quantizer names')
expect(len(LATE_FP) == 13 and len(LATE_FP_EXCLUDED) == 4, 'Expected 13 hookable FP32 late sites and 4 excluded out_proj inputs')


def update_alpha(estimator, bc):
    expect(estimator in ESTIMATORS, f'estimator must be one of {ESTIMATORS}, got {estimator!r}')
    return 1.0 / (bc + 1) if estimator == 'cumulative' else EMA_ALPHA


class StreamMoments:
    """Source is one pseudo-batch; each test batch has equal weight (cumulative) or weight EMA_ALPHA (ema)."""
    def __init__(self, mean, second, eps=1e-6, estimator='cumulative'):
        self.m = torch.as_tensor(mean, dtype=torch.float64).detach().cpu().clone()
        self.q = torch.as_tensor(second, dtype=torch.float64).detach().cpu().clone()
        self.bc = 1
        self.eps = eps
        self.estimator = estimator
        update_alpha(estimator, self.bc)

    def statistics(self):
        return self.m.clone(), (self.q - self.m.square()).clamp_min(self.eps).sqrt()

    def update(self, batch_mean, batch_q):
        batch_mean = batch_mean.detach().to(device='cpu', dtype=torch.float64)
        batch_q = batch_q.detach().to(device='cpu', dtype=torch.float64)
        expect(torch.isfinite(batch_mean).all() and torch.isfinite(batch_q).all(),
               'Non-finite test-stream moments')
        alpha = update_alpha(self.estimator, self.bc)
        self.m = (1 - alpha) * self.m + alpha * batch_mean
        self.q = (1 - alpha) * self.q + alpha * batch_q
        self.bc += 1


class GlobalMeanStd:
    """Official global_cls.py::_shift cumulative path: mu_t/sig_t start at source mean/std (bc=1),
    each batch averages in h.mean(0) and h.std(0, unbiased=False) with weight 1/(bc+1) (ema: EMA_ALPHA)."""
    def __init__(self, mean, std, estimator='cumulative'):
        self.mu = torch.as_tensor(mean, dtype=torch.float64).detach().cpu().clone()
        self.sig = torch.as_tensor(std, dtype=torch.float64).detach().cpu().clone()
        self.bc = 1
        self.estimator = estimator
        update_alpha(estimator, self.bc)

    def statistics(self):
        return self.mu.clone(), self.sig.clone()

    def update(self, batch_mean, batch_std):
        batch_mean = batch_mean.detach().to(device='cpu', dtype=torch.float64)
        batch_std = batch_std.detach().to(device='cpu', dtype=torch.float64)
        expect(torch.isfinite(batch_mean).all() and torch.isfinite(batch_std).all(),
               'Non-finite global test-stream statistics')
        alpha = update_alpha(self.estimator, self.bc)
        self.mu = (1 - alpha) * self.mu + alpha * batch_mean
        self.sig = (1 - alpha) * self.sig + alpha * batch_std
        self.bc += 1


# ---- helpers ----
def acc64(values):
    values = values.detach()
    return (values.cpu() if values.device.type == 'mps' else values).to(torch.float64)  # MPS has no float64


def check_shape(values, name, sequence_first, n_channels=None):
    """n_channels=None (source collection) accepts the site's actual last dimension; otherwise it must match."""
    if name == LATE_GLOBAL_Q:
        expect(values.ndim == 2 and (n_channels is None or values.shape[1] == n_channels),
               f'{name}: expected [B, C] (ln_post CLS) with C={n_channels}, got {tuple(values.shape)}')
        return
    expect(values.ndim == 3, f'{name}: expected a 3-D token tensor, got {tuple(values.shape)}')
    tokens = values.shape[0] if sequence_first else values.shape[1]
    expect(tokens == 50 and (n_channels is None or values.shape[-1] == n_channels),
           f'{name}: expected {"[50, B, C]" if sequence_first else "[B, 50, C]"} with C={n_channels}, got {tuple(values.shape)}')


def stat_dims(values):
    return tuple(range(values.ndim - 1))  # every axis except channels: (token, batch) for local sites, (batch,) for the global CLS site


def clamp_ratio(numerator, denominator, what, clamp_min, clamp_max):
    numerator, denominator = numerator.to(torch.float64), denominator.to(torch.float64)
    if not (torch.isfinite(numerator).all() and torch.isfinite(denominator).all() and (numerator > 0).all() and (denominator > 0).all()):
        raise ValueError(f'{what}: ratio needs finite positive statistics (no silent fallback); '
                         f'numerator min={numerator.min().item()}, denominator min={denominator.min().item()}')
    return (numerator / denominator).clamp(clamp_min, clamp_max)


def manual_quantize(module, values):
    """Same arithmetic as AffineActivationQuantizer.forward (quant/activation_quant.py)."""
    zero_point = module.zero_point.round()
    codes = ((values.float() / module.scale.float()).round() + zero_point).clamp(0, (1 << module.bits) - 1)
    return ((codes - zero_point) * module.scale.float()).to(values.dtype)


def fp_site(model, name):
    """FP32 module (and hook kind) that sees the same activation as the W3A3 quantizer `name`."""
    if name == LATE_GLOBAL_Q:
        return model.visual.ln_post, 'output'  # ln_post(CLS) output = input of x @ visual.proj (visual.proj is a Parameter)
    block = model.visual.transformer.resblocks[int(name.split('.')[3])]
    if name.endswith('attn.qkv_input_quantizer'):
        return block.attn, 'pre'  # nn.MultiheadAttention called as attn(ln_1(x), ln_1(x), ln_1(x))
    if name.endswith('mlp.c_fc.input_quantizer'):
        return block.mlp.c_fc, 'pre'  # ln_2(x)
    if name.endswith('mlp.c_proj.input_quantizer'):
        return block.mlp.c_proj, 'pre'  # gelu(c_fc(.)) output
    raise ValueError(f'{name}: no hookable FP32 site')


def late_sites(model, kind):
    """{name: (module, hook kind)} for the 17 W3A3 quantizers or the 13 hookable FP32 sites (12 local + ln_post)."""
    expect(kind in KINDS, f'kind must be one of {KINDS}, got {kind!r}')
    if kind == 'w3a3':
        modules = dict(model.named_modules())
        expect(all(name in modules and isinstance(modules[name], AffineActivationQuantizer) for name in LATE_Q),
               'Expected the 17 Exp 2-late quantizers in the W3A3 image encoder')
        expect(all(modules[name].bits == 3 and modules[name].enabled and not modules[name].qdrop_enabled for name in LATE_Q),
               'Exp 2-late targets must be enabled A3 quantizers with QDrop off')
        return {name: (modules[name], 'pre') for name in LATE_Q}
    sites = {name: fp_site(model, name) for name in LATE_FP}
    for name, (module, hook_kind) in sites.items():
        expect(type(module) in (nn.MultiheadAttention, nn.Linear) or (hook_kind == 'output' and module is model.visual.ln_post),
               f'Unexpected FP32 site for {name}: {type(module).__name__}')
    return sites


# ---- source statistics (channel mean/std, float64) ----
def new_stats(n_channels):
    return {'sum': torch.zeros(n_channels, dtype=torch.float64), 'sumsq': torch.zeros(n_channels, dtype=torch.float64), 'count': 0}


def accumulate(stats, values, name):
    expect(values.shape[-1] == stats['sum'].numel(), f'{name}: channel count changed during source collection')
    x = acc64(values)
    dims = stat_dims(x)
    stats['sum'] += x.sum(dim=dims).cpu()
    stats['sumsq'] += x.square().sum(dim=dims).cpu()
    stats['count'] += math.prod(x.shape[:-1])


def finalize(stats, name):
    expect(stats['count'] > 0, f'{name}: no source samples')
    mean = stats['sum'] / stats['count']
    var = stats['sumsq'] / stats['count'] - mean.square()
    if not (var > 0).all():
        raise ValueError(f'{name}: non-positive source channel variance (min {var.min().item():.3e}); a = std_s/std_t undefined')
    return {'ch_mean': mean, 'ch_std': var.sqrt(), 'count': stats['count'], 'n_channels': mean.numel()}


def collect_source_stats(model, kind, data_loader, device):
    """One pass over `data_loader` (Section 4.5: CINIC-10 valid) -> {name: {'ch_mean', 'ch_std', 'count', 'n_channels'}} at the late sites of `kind`.
    n_channels is the site's actual last dimension (read from the first batch, then checked on every batch)."""
    sites = late_sites(model, kind)
    raw = {}
    handles = []

    def add(name, values):
        if name not in raw:
            raw[name] = new_stats(values.shape[-1])
        accumulate(raw[name], values, name)

    def pre_hook(name):
        def pre(module, inputs):
            if isinstance(module, nn.MultiheadAttention):
                expect(len(inputs) == 3 and inputs[0] is inputs[1] is inputs[2], f'{name}: FP32 attention must be called as attn(x, x, x)')
            check_shape(inputs[0], name, sequence_first=kind == 'fp32')
            add(name, inputs[0])
        return pre

    def post_hook(name):
        def post(module, inputs, output):
            check_shape(output, name, sequence_first=True)
            add(name, output)
        return post

    try:
        for name, (module, hook_kind) in sites.items():
            handles.append(module.register_forward_pre_hook(pre_hook(name)) if hook_kind == 'pre'
                           else module.register_forward_hook(post_hook(name)))
        with torch.inference_mode():
            for images, _ in data_loader:
                model.encode_image(images.to(device=device, dtype=model.dtype))
    finally:
        for handle in handles:
            handle.remove()
    expect(set(raw) == set(sites), f'source collection did not reach every {kind} late site')
    return {name: finalize(raw[name], name) for name in sites}


def compute_source_stats(model, source_loader, kind, checkpoint=None, device=None):
    """collect_source_stats() over the whole `source_loader`, printing the checkpoint path and the number of source images.
    Nothing is read from or written to disk."""
    device = next(model.parameters()).device if device is None else device
    seen = {'images': 0, 'batches': 0}

    def counted():
        for images, labels in source_loader:
            seen['images'] += len(images)
            seen['batches'] += 1
            yield images, labels

    stats = collect_source_stats(model, kind, counted(), device)
    dataset = getattr(source_loader, 'dataset', None)
    expect(dataset is None or seen['images'] == len(dataset), f'source pass saw {seen["images"]} images, loader dataset has {len(dataset)}')
    print(f'QuAR source statistics ({kind}): checkpoint={checkpoint}, images={seen["images"]:,} '
          f'({seen["batches"]} batches), sites={len(stats)}, channels per site={sorted(Counter(s["n_channels"] for s in stats.values()).items())}')
    return stats


def check_source_stats(stats, kind):
    """Validate a collect_source_stats() dict for `kind` (site names, per-site channel counts, finite statistics, std > 0)."""
    expect(isinstance(stats, dict), 'source_stats must be the dict returned by collect_source_stats()')
    expected = LATE_Q if kind == 'w3a3' else LATE_FP
    expect(set(stats) == set(expected), f'source_stats: site names differ from the {kind} late sites')
    for name in expected:
        s = stats[name]
        n_channels = s.get('n_channels')
        expect(isinstance(n_channels, int) and n_channels > 0, f'source_stats: {name} needs a positive integer n_channels')
        expect(tuple(s['ch_mean'].shape) == (n_channels,) == tuple(s['ch_std'].shape), f'source_stats: {name} channel count differs')
        expect(torch.isfinite(s['ch_mean']).all() and torch.isfinite(s['ch_std']).all() and (s['ch_std'] > 0).all(),
               f'source_stats: {name} needs finite statistics and positive std')
    return stats


# ---- adapter ----
class QuARAdapter:
    """attach() -> (reset() once per domain, evaluate) ... -> detach(). Hooks are this adapter's only side effect."""

    def __init__(self, model, source_stats, kind='w3a3', lam_local=0.5, lam_global=1.0, clip=3.0, eps=1e-6, estimator='cumulative'):
        expect(kind in KINDS, f'kind must be one of {KINDS}, got {kind!r}')
        expect(estimator in ESTIMATORS, f'estimator must be one of {ESTIMATORS}, got {estimator!r}')
        self.estimator = estimator
        expect(clip >= 1 and eps > 0, 'clip must be >= 1 and eps > 0')
        self.model, self.kind, self.eps = model, kind, eps
        self.clamp_min, self.clamp_max = 1 / clip, clip
        self.sites = late_sites(model, kind)
        self.source = check_source_stats(source_stats, kind)
        self.lambdas = {name: (lam_global if name == LATE_GLOBAL_Q else lam_local) for name in self.sites}
        self.streams = {}
        self.calls, self.checks = Counter(), {}
        self.handles, self.snapshot = [], None
        self.reset()

    # -- state of the model that must be unchanged after detach --
    def _hook_keys(self):
        return {name: (tuple(m._forward_pre_hooks), tuple(m._forward_hooks)) for name, m in self.model.named_modules()}

    def _take_snapshot(self):
        quantizers = {name: m for name, m in self.model.named_modules() if isinstance(m, AffineActivationQuantizer)}
        return {'quantizers': {name: (m, m.scale, m.zero_point, m.scale.detach().clone(), m.zero_point.detach().clone(), m.enabled, m.qdrop_enabled)
                               for name, m in quantizers.items()},
                'hooks': self._hook_keys()}

    def _verify(self, snapshot, label):
        for name, (module, scale, zero_point, scale_value, zero_value, enabled, qdrop) in snapshot['quantizers'].items():
            expect(module.scale is scale and module.zero_point is zero_point, f'{label}: {name} scale/zero_point object changed')
            expect(torch.equal(module.scale.detach(), scale_value) and torch.equal(module.zero_point, zero_value), f'{label}: {name} scale/zero_point values changed')
            expect(module.enabled == enabled and module.qdrop_enabled == qdrop, f'{label}: {name} enabled/QDrop flags changed')
        expect(self._hook_keys() == snapshot['hooks'], f'{label}: hook registry differs from before attach()')

    # -- streams --
    def _new_stream(self, name):
        source = self.source[name]
        if name == LATE_GLOBAL_Q:
            return GlobalMeanStd(source['ch_mean'], source['ch_std'], self.estimator)
        return StreamMoments(source['ch_mean'], source['ch_std'].square() + source['ch_mean'].square(), self.eps, self.estimator)

    def reset(self):
        """Every site back to the source pseudo-batch (bc=1). Call once at the start of each domain."""
        self.streams = {name: self._new_stream(name) for name in self.sites}
        self.calls, self.checks = Counter(), {}

    def mismatch(self):
        """Current test statistics vs source (generate_intermediate_activation_mismatch.py::compute_mismatch definition):
        d_mu = mean over channels of |mu_t - mu_s|, d_sigma = mean over channels of |sigma_t - sigma_s|, d = d_mu + d_sigma.
        'pooled' concatenates the channels of every site; 'per_site' is per site. Read-only."""
        mu_all, sig_all, per_site = [], [], {}
        for name in self.sites:
            mu_t, sig_t = self.streams[name].statistics()
            md = (mu_t - self.source[name]['ch_mean'].to(torch.float64)).abs()
            sd = (sig_t - self.source[name]['ch_std'].to(torch.float64)).abs()
            mu_all.append(md)
            sig_all.append(sd)
            per_site[name] = {'d_mu': md.mean().item(), 'd_sigma': sd.mean().item(), 'd': md.mean().item() + sd.mean().item(),
                              'n_channels': md.numel(), 'bc': self.streams[name].bc}
        d_mu, d_sigma = torch.cat(mu_all).mean().item(), torch.cat(sig_all).mean().item()
        return {'pooled': {'d_mu': d_mu, 'd_sigma': d_sigma, 'd': d_mu + d_sigma, 'n_channels': sum(t.numel() for t in mu_all)},
                'per_site': per_site}

    def state(self):
        """Copy of the source statistics and the current test statistics (local: m, q, bc; global: mu_t, sigma_t, bc)."""
        test = {}
        for name, stream in self.streams.items():
            if isinstance(stream, GlobalMeanStd):
                test[name] = {'type': 'global', 'mu_t': stream.mu.clone(), 'sigma_t': stream.sig.clone(), 'bc': stream.bc}
            else:
                test[name] = {'type': 'local', 'm': stream.m.clone(), 'q': stream.q.clone(), 'bc': stream.bc}
        source = {name: {'ch_mean': s['ch_mean'].clone(), 'ch_std': s['ch_std'].clone(), 'count': s['count'], 'n_channels': s['n_channels']}
                  for name, s in self.source.items()}
        return {'kind': self.kind, 'estimator': self.estimator, 'ema_alpha': EMA_ALPHA if self.estimator == 'ema' else None,
                'lambdas': dict(self.lambdas), 'clip': self.clamp_max, 'eps': self.eps, 'sites': list(self.sites),
                'source': source, 'test': test}

    def _correct(self, values, name):
        source, stream, lam = self.source[name], self.streams[name], self.lambdas[name]
        x = acc64(values)
        flat = x.reshape(-1, x.shape[-1])
        inclusive = name == LATE_GLOBAL_Q
        if inclusive:
            # global (official cumulative, inclusive): update mean/std first, then correct with the updated state
            expect(isinstance(stream, GlobalMeanStd), f'{name}: global site must use the mean/std stream')
            stream.update(flat.mean(0), flat.std(0, unbiased=False))
        else:
            # local (lag): correct with the pre-update mean/second moment, then update
            expect(isinstance(stream, StreamMoments), f'{name}: local site must use the mean/second-moment stream')
            batch_mean, batch_q = flat.mean(0), flat.square().mean(0)
        mu_t, std_t = stream.statistics()
        a = clamp_ratio(source['ch_std'], std_t + self.eps, f'{name} std_s/std_t', self.clamp_min, self.clamp_max)
        cast = lambda t: t.to(torch.float32).to(values.device)
        corrected = ((1 - lam) * values + lam * (cast(a) * (values - cast(mu_t)) + cast(source['ch_mean']))).to(values.dtype)
        if not inclusive:
            stream.update(batch_mean, batch_q)
        return corrected

    # -- hooks --
    def attach(self):
        expect(not self.handles, 'attach() called twice without detach()')
        self.snapshot = self._take_snapshot()
        if self.kind == 'w3a3':
            self._install_q()
        else:
            self._install_fp()
        return self

    def _install_q(self):
        """W3A3: replace the quantizer input with x' (forward_pre_hook); the quantized x' goes on (no inverse correction)."""
        for name, (module, _) in self.sites.items():
            pending = {}
            def pre(module, inputs, name=name, pending=pending):
                check_shape(inputs[0], name, sequence_first=False, n_channels=self.source[name]['n_channels'])
                self.calls[name] += 1
                corrected = self._correct(inputs[0], name)
                if name not in self.checks:
                    pending['check'] = corrected
                return (corrected,) + tuple(inputs[1:])
            def post(module, inputs, output, name=name, pending=pending):
                if 'check' in pending:
                    corrected = pending.pop('check')
                    expect(inputs[0] is corrected, f'{name}: quantizer did not receive the corrected input')
                    self.checks[name] = (output - manual_quantize(module, corrected)).abs().max().item()
            self.handles.append(module.register_forward_pre_hook(pre))
            self.handles.append(module.register_forward_hook(post))

    def _install_fp(self):
        """FP32: pre-hook replaces the module input (attn: all of q, k, v = same x'); ln_post forward_hook replaces its CLS output."""
        for name, (module, kind) in self.sites.items():
            if kind == 'pre':
                def pre(module, inputs, name=name):
                    if isinstance(module, nn.MultiheadAttention):
                        expect(len(inputs) == 3 and inputs[0] is inputs[1] is inputs[2], f'{name}: FP32 attention must be called as attn(x, x, x)')
                    check_shape(inputs[0], name, sequence_first=True, n_channels=self.source[name]['n_channels'])
                    self.calls[name] += 1
                    corrected = self._correct(inputs[0], name)
                    return (corrected, corrected, corrected) if len(inputs) == 3 else (corrected,) + tuple(inputs[1:])
                self.handles.append(module.register_forward_pre_hook(pre))
            else:
                def post(module, inputs, output, name=name):
                    check_shape(output, name, sequence_first=True, n_channels=self.source[name]['n_channels'])
                    self.calls[name] += 1
                    return self._correct(output, name)
                self.handles.append(module.register_forward_hook(post))

    def detach(self):
        expect(self.snapshot is not None, 'detach() called before attach()')
        for handle in self.handles:  # only this adapter's handles; pre-existing hooks are untouched
            handle.remove()
        self.handles = []
        for name, (module, scale, zero_point, _, _, enabled, qdrop) in self.snapshot['quantizers'].items():
            module._parameters['scale'] = scale
            module._buffers['zero_point'] = zero_point
            module.enabled, module.qdrop_enabled = enabled, qdrop
        snapshot, self.snapshot = self.snapshot, None
        self._verify(snapshot, 'QuARAdapter.detach')

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()
        return False
