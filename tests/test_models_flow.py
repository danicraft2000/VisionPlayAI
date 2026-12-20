import pytest

torch = pytest.importorskip("torch")

from visionengine.diffusion import SamplerConfig, flow_loss, sample, shift_t  # noqa: E402
from visionengine.models.dit import VideoDiT  # noqa: E402
from visionengine.models.discriminator import PatchDiscriminator3d, d_hinge_loss, g_hinge_loss  # noqa: E402
from visionengine.models.text_encoder import TextEncoder  # noqa: E402
from visionengine.models.vae import VideoVAE, vae_loss  # noqa: E402


def tiny_vae():
    torch.manual_seed(0)
    return VideoVAE(base=16, mults=(1, 2, 2, 2), blocks=1, z_ch=4).eval()


def test_vae_shapes_and_frame_rule():
    vae = tiny_vae()
    x = torch.rand(2, 3, 17, 32, 48) * 2 - 1
    with torch.no_grad():
        rec, mean, logvar = vae(x)
    assert mean.shape == (2, 4, 5, 4, 6) and rec.shape == x.shape
    loss, parts = vae_loss(rec, x, mean, logvar)
    assert loss.ndim == 0 and set(parts) == {"rec", "kl", "cor"}
    with pytest.raises(ValueError):
        vae.encode(torch.zeros(1, 3, 16, 32, 48))  # precisa de 1 + 4k quadros
    with pytest.raises(ValueError):
        vae.encode(torch.zeros(1, 3, 17, 30, 48))  # múltiplos de 8


def test_vae_shortcut_carries_block_colors():
    """Com o atalho (como no DC-AE) a média de cada bloco vai direto ao latente e volta: zerando o caminho
    principal, um vídeo de blocos lisos sai igual, alinhado no tempo e no espaço, inteiro ou em pedaços."""
    torch.manual_seed(0)
    vae = VideoVAE(base=16, mults=(1, 2, 2, 2), blocks=1, z_ch=4, shortcut=True).eval()
    with torch.no_grad():
        for conv in (vae.encoder.conv_out.conv, vae.decoder.conv_out.conv):
            conv.weight.zero_()
            conv.bias.zero_()
    # uma cor por grupo de quadros do latente (0 | 1-4 | 5-8 | ...) mais uma rampa na horizontal: a média de
    # cada bloco é o valor no centro dele, e a ampliação bilinear refaz a rampa (longe da borda) no lugar certo
    lat = torch.rand(1, 3, 5, 1, 1) * 1.6 - 0.8
    ramp = (torch.arange(48) + 0.5).view(1, 1, 1, 1, 48) / 48 * 0.4 - 0.2
    x = lat.repeat_interleave(4, 2)[:, :, 3:].expand(1, 3, 17, 32, 48) + ramp
    with torch.no_grad():
        rec, mean, _ = vae(x, sample=False)
        assert torch.allclose(rec[..., 4:-4], x[..., 4:-4], atol=1e-5)
        assert torch.allclose(vae.decode_chunked(mean, chunk=2), rec, atol=1e-5)
    from visionengine.models import build_vae
    old = build_vae({"base": 16, "mults": [1, 2, 2, 2], "blocks": 1, "z_ch": 4})
    assert not old.shortcut and old.encoder.short is None and old.decoder.short is None  # treinos antigos
    shift = torch.tensor([0.1, 0.0, -0.1]).view(1, 3, 1, 1, 1)
    _, parts = vae_loss(x + shift, x, torch.zeros(1, 1), torch.zeros(1, 1))
    assert abs(float(parts["rec"]) - 0.2 / 3) < 1e-6 and abs(float(parts["cor"]) - 0.2 / 3) < 1e-6


def test_vae_is_causal():
    vae = tiny_vae()
    x = torch.rand(1, 3, 17, 32, 32) * 2 - 1
    y = x.clone()
    y[:, :, 9:] = torch.rand_like(y[:, :, 9:])  # muda só o futuro
    with torch.no_grad():
        _, ma, _ = vae.encode(x, sample=False)
        _, mb, _ = vae.encode(y, sample=False)
        # latentes 0..2 cobrem os quadros 0..8
        assert torch.allclose(ma[:, :, :3], mb[:, :, :3], atol=1e-5)
        za = torch.randn(1, 4, 5, 4, 4)
        zb = za.clone()
        zb[:, :, 3:] = torch.randn_like(zb[:, :, 3:])
        da, db = vae.decode(za), vae.decode(zb)
        assert torch.allclose(da[:, :, :9], db[:, :, :9], atol=1e-5)


def test_vae_streaming_decode_is_exact():
    vae = tiny_vae()
    z = torch.randn(1, 4, 7, 4, 6)
    with torch.no_grad():
        full = vae.from_latent(z)
        for chunk in (1, 2, 3, 5):
            assert torch.allclose(vae.decode_chunked(z, chunk), full, atol=1e-4)
        parts = torch.cat(list(vae.iter_decode(z, 2)), dim=2)
        assert torch.allclose(parts, full, atol=1e-4)


def tiny_dit():
    torch.manual_seed(0)
    return VideoDiT(in_ch=4, dim=64, depth=2, heads=2, text_dim=32, num_genres=8, num_channels=4)


def cond(b=2, L=6):
    return {"text": torch.randn(b, L, 32), "text_mask": torch.ones(b, L, dtype=torch.long),
            "text_pooled": torch.randn(b, 32), "genre": torch.tensor([1, 0][:b]), "channel": torch.tensor([2, 0][:b])}


def test_vae_norm_keeps_the_color_of_each_frame():
    """O GroupNorm com 1 canal por grupo (VAE pequeno) zerava um quadro de cor lisa: a cor média
    sumia e a reconstrução saía cinza. O ChannelNorm normaliza cada pixel nos canais e guarda a cor."""
    from visionengine.models.vae import ChannelNorm, FrameNorm
    torch.manual_seed(0)
    warm = torch.randn(1, 32, 1, 1, 1).expand(1, 32, 2, 6, 6)  # quadro "liso": um vetor por pixel
    cold = torch.randn(1, 32, 1, 1, 1).expand(1, 32, 2, 6, 6)
    old = FrameNorm(32)
    assert old(warm).abs().max() < 1e-3 and old(cold).abs().max() < 1e-3  # a cor some
    new = ChannelNorm(32)
    assert (new(warm) - new(cold)).abs().mean() > 0.5  # a cor fica
    x = torch.randn(2, 32, 3, 8, 10)
    assert torch.allclose(new(x)[..., :4, :5], new(x[..., :4, :5]), atol=1e-6)  # não depende do tamanho do quadro
    assert VideoVAE(base=16, mults=(1, 2), blocks=1, z_ch=4, time_down=(True,)).norm_kind == "channel"
    from visionengine.models import build_vae
    small = {"base": 16, "mults": [1, 2], "blocks": 1, "z_ch": 4, "time_down": [True]}
    assert build_vae(small).norm_kind == "group"  # config sem 'norm' = treino antigo, feito com GroupNorm
    assert build_vae(dict(small, norm="channel")).norm_kind == "channel"
    with pytest.raises(ValueError):
        VideoVAE(base=16, mults=(1, 2), blocks=1, z_ch=4, time_down=(True,), norm="batch")


def test_dit_shapes_zero_init_and_gradients():
    dit = tiny_dit()
    x = torch.randn(2, 4, 3, 8, 6)
    t = torch.rand(2)
    out = dit(x, t, **cond())
    assert out.shape == x.shape
    assert out.abs().max() == 0  # adaLN-Zero: começa como identidade (saída zero)
    tokens, grid = dit.patchify(x)
    assert torch.equal(dit.unpatchify(tokens, grid), x)
    loss = flow_loss(dit, x, cond())
    loss.backward()
    assert dit.final.weight.grad is not None and dit.final.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        dit(torch.randn(1, 4, 3, 7, 6), torch.rand(1), **cond(1))


def test_text_encoder_and_discriminator():
    enc = TextEncoder(300, dim=32, depth=2, heads=2, max_len=12)
    ids = torch.randint(0, 300, (2, 12))
    mask = torch.ones(2, 12, dtype=torch.long)
    mask[1, 5:] = 0
    tokens, pooled = enc(ids, mask)
    assert tokens.shape == (2, 12, 32) and pooled.shape == (2, 32)
    ids2 = ids.clone()
    ids2[1, 6:] = 0  # o que está fora da máscara não muda o resumo
    _, pooled2 = enc(ids2, mask)
    assert torch.allclose(pooled[1], pooled2[1], atol=1e-5)
    d = PatchDiscriminator3d(base=8, layers=2)
    logits = d(torch.randn(1, 3, 9, 32, 32))
    assert logits.ndim == 5
    assert d_hinge_loss(logits, -logits).ndim == 0 and g_hinge_loss(logits).ndim == 0


def test_flow_sampler_recovers_target_with_exact_velocity():
    c = torch.full((1, 2, 3, 2, 2), 0.7)

    def model_fn(x, t, ctx_mask=None, **_):  # velocidade exata para um único ponto de dados c
        return (x - c) / t.view(-1, 1, 1, 1, 1).clamp(min=1e-6)

    for method in ("euler", "heun"):
        out = sample(model_fn, c.shape, {}, None, SamplerConfig(steps=7, cfg=1.0, method=method, shift=3.0), "cpu",
                     generator=torch.Generator().manual_seed(1))
        assert torch.allclose(out, c, atol=1e-4), method


def test_flow_context_frames_are_kept_and_masked_in_loss():
    ctx = torch.randn(1, 2, 4, 2, 2)
    mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    out = sample(lambda x, t, ctx_mask=None, **_: torch.zeros_like(x), ctx.shape, {}, None,
                 SamplerConfig(steps=3, cfg=1.0), "cpu", context=ctx, ctx_mask=mask)
    assert torch.equal(out[:, :, :2], ctx[:, :, :2])
    # a perda ignora os quadros de contexto: um modelo que erra só ali tem perda igual
    x0 = torch.randn(1, 2, 4, 2, 2)
    torch.manual_seed(0)
    l1 = flow_loss(lambda xt, t, ctx_mask=None: torch.zeros_like(xt), x0, {}, t=torch.tensor([0.5]), ctx_mask=mask)
    torch.manual_seed(0)

    def wrong_on_ctx(xt, t, ctx_mask=None):
        y = torch.zeros_like(xt)
        y[:, :, :2] = 100.0
        return y
    l2 = flow_loss(wrong_on_ctx, x0, {}, t=torch.tensor([0.5]), ctx_mask=mask)
    assert torch.allclose(l1, l2)
    ts = shift_t(torch.linspace(0, 1, 11), 3.0)
    assert torch.all(ts[1:] >= ts[:-1]) and ts[0] == 0 and ts[-1] == 1
