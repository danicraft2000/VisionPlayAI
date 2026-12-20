"""VAE 3D causal para vídeo, escrito do zero.

Comprime 8x na altura e na largura e 4x no tempo. "Causal" quer dizer que
cada quadro só enxerga quadros anteriores: o primeiro quadro é codificado
sozinho e o vídeo precisa ter 1 + 4k quadros (17, 33, 49...). Isso permite
codificar e decodificar vídeos longos em pedaços, emendando sem costura.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F


def _groups(ch: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class FrameNorm(nn.GroupNorm):
    """GroupNorm calculado quadro a quadro: não mistura quadros futuros (mantém a causalidade)."""

    def __init__(self, ch: int):
        super().__init__(_groups(ch), ch)

    def forward(self, x):
        b, c, t, h, w = x.shape
        y = super().forward(x.transpose(1, 2).reshape(b * t, c, h, w))
        return y.reshape(b, t, c, h, w).transpose(1, 2)


class ChannelNorm(nn.Module):
    """LayerNorm nos canais de cada pixel, quadro a quadro (o padrão do VAE).

    Não usa estatística do quadro inteiro. Por isso a cor média de cada quadro
    passa pela rede: o GroupNorm com um canal por grupo (VAE pequeno) apagava a
    cor e a luz médias e a reconstrução saía cinza. E o resultado não depende do
    tamanho do quadro: o que treinou em 192x80 funciona igual em 768x320.
    """

    def __init__(self, ch: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ch))
        self.bias = nn.Parameter(torch.zeros(ch))
        self.eps = eps

    def forward(self, x):
        # o layer_norm do PyTorch acumula média e variância em fp32 mesmo com entrada bf16/fp16
        y = F.layer_norm(x.movedim(1, -1), (x.shape[1],), self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)
        return y.movedim(-1, 1).contiguous()


def make_norm(ch: int, kind: str = "channel") -> nn.Module:
    """'channel' (padrão): ChannelNorm. 'group': o GroupNorm quadro a quadro das versões antigas."""
    if kind == "channel":
        return ChannelNorm(ch)
    if kind == "group":
        return FrameNorm(ch)
    raise ValueError(f"vae.norm desconhecida: {kind} (use channel ou group)")


class CausalConv3d(nn.Module):
    """Conv3d que só olha para trás no tempo (repete o 1º quadro como passado).

    No modo stream guarda os últimos quadros de entrada e continua de onde
    parou no pedaço seguinte: decodificar em pedaços dá o mesmo resultado que
    decodificar tudo de uma vez.
    """

    def __init__(self, cin: int, cout: int, k=(3, 3, 3), stride=(1, 1, 1)):
        super().__init__()
        kt, kh, kw = k
        self.pad_t = kt - 1
        self.pad_hw = (kw // 2, kw // 2, kh // 2, kh // 2)
        self.conv = nn.Conv3d(cin, cout, k, stride=stride)
        self.stream, self.cache = False, None

    def forward(self, x):
        x = F.pad(x, self.pad_hw)
        if self.pad_t:
            if self.stream and self.cache is not None:
                x = torch.cat([self.cache, x], dim=2)
            else:
                x = torch.cat([x[:, :, :1].expand(-1, -1, self.pad_t, -1, -1), x], dim=2)
            if self.stream:
                self.cache = x[:, :, -self.pad_t:].detach()
        return self.conv(x)


class ResBlock3d(nn.Module):
    def __init__(self, cin: int, cout: int, norm: str = "channel"):
        super().__init__()
        self.n1, self.c1 = make_norm(cin, norm), CausalConv3d(cin, cout)
        self.n2, self.c2 = make_norm(cout, norm), CausalConv3d(cout, cout)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return self.skip(x) + h


class Down(nn.Module):
    """Reduz 2x no espaço e, se time=True, 2x no tempo (T -> (T-1)/2 + 1)."""

    def __init__(self, ch: int, time: bool):
        super().__init__()
        self.conv = CausalConv3d(ch, ch, k=(3, 3, 3), stride=(2 if time else 1, 2, 2))

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    """Aumenta 2x no espaço e, se time=True, 2x no tempo (T -> 2T - 1)."""

    def __init__(self, ch: int, time: bool):
        super().__init__()
        self.time = time
        self.conv = CausalConv3d(ch, ch)
        self.stream, self.started = False, False

    def forward(self, x):
        if self.time:
            x = x.repeat_interleave(2, dim=2)
            if not (self.stream and self.started):
                x = x[:, :, 1:]  # só o primeiro quadro do vídeo não se repete
            self.started = self.stream
        b, c, t, h, w = x.shape
        x = F.interpolate(x.transpose(1, 2).reshape(b * t, c, h, w), scale_factor=2, mode="nearest")
        x = x.reshape(b, t, c, h * 2, w * 2).transpose(1, 2)
        return self.conv(x)


def block_mean(x, time_factor: int, space_factor: int):
    """Média de cada bloco do vídeo, alinhada aos quadros do latente (causal).

    O 1º quadro do latente é a média do 1º quadro do vídeo; cada quadro seguinte é a
    média dos próximos time_factor quadros. No espaço, blocos de space_factor pixels.
    """
    first, rest = x[:, :, :1], x[:, :, 1:]
    if rest.shape[2]:
        b, c, t, h, w = rest.shape
        x = torch.cat([first, rest.reshape(b, c, t // time_factor, time_factor, h, w).mean(3)], dim=2)
    else:
        x = first
    return F.avg_pool3d(x, (1, space_factor, space_factor))


class ShortcutUp(nn.Module):
    """Amplia o atalho do decodificador: cada quadro do latente vira time_factor quadros
    (o 1º do vídeo vira um só) e cada quadro é ampliado de forma suave (bilinear), sem
    os quadradinhos de repetir o pixel. No modo stream continua o pedaço anterior."""

    def __init__(self, time_factor: int, space_factor: int):
        super().__init__()
        self.tf, self.sf = time_factor, space_factor
        self.stream, self.started = False, False

    def forward(self, y):
        y = y.repeat_interleave(self.tf, dim=2)
        if not (self.stream and self.started):
            y = y[:, :, self.tf - 1:]  # só o primeiro quadro do vídeo não se repete
        self.started = self.stream
        b, c, t, h, w = y.shape
        y = F.interpolate(y.transpose(1, 2).reshape(b * t, c, h, w), scale_factor=self.sf, mode="bilinear",
                          align_corners=False)
        return y.reshape(b, t, c, h * self.sf, w * self.sf).transpose(1, 2)


def _init_shortcut(conv: nn.Conv3d, spread: bool) -> None:
    """Começa o atalho como no DC-AE, sem nada a aprender: o codificador copia cada cor
    em canais do latente (canal c recebe a cor c % 3) e o decodificador tira a média
    deles. Ida e volta dão a cor original desde o passo 0; o treino ajusta a partir daí."""
    with torch.no_grad():
        conv.weight.zero_()
        conv.bias.zero_()
        w = conv.weight[:, :, 0, 0, 0]
        if spread:  # codificador: [z_ch, 3]
            for c in range(w.shape[0]):
                w[c, c % w.shape[1]] = 1.0
        else:  # decodificador: [3, z_ch]
            for k in range(w.shape[0]):
                idx = list(range(k, w.shape[1], w.shape[0]))
                w[k, idx] = 1.0 / len(idx)


class Encoder(nn.Module):
    def __init__(self, in_ch, base, mults, blocks, z_ch, time_down, norm="channel", shortcut=False):
        super().__init__()
        self.conv_in = CausalConv3d(in_ch, base)
        self.factors = (2 ** sum(bool(t) for t in time_down), 2 ** (len(mults) - 1))
        # atalho (como no DC-AE): a média de cada bloco entra direto no latente
        self.short = nn.Conv3d(in_ch, z_ch, 1) if shortcut else None
        if self.short is not None:
            _init_shortcut(self.short, spread=True)
        layers, ch = [], base
        for i, m in enumerate(mults):
            out = base * m
            for _ in range(blocks):
                layers.append(ResBlock3d(ch, out, norm))
                ch = out
            if i < len(mults) - 1:
                layers.append(Down(ch, time=time_down[i]))
        self.body = nn.Sequential(*layers)
        self.mid = nn.Sequential(ResBlock3d(ch, ch, norm), ResBlock3d(ch, ch, norm))
        self.norm = make_norm(ch, norm)
        self.conv_out = CausalConv3d(ch, 2 * z_ch)

    def forward(self, x):
        h = self.conv_out(F.silu(self.norm(self.mid(self.body(self.conv_in(x))))))
        if self.short is None:
            return h
        mean, logvar = h.chunk(2, dim=1)
        return torch.cat([mean + self.short(block_mean(x, *self.factors)), logvar], dim=1)


class Decoder(nn.Module):
    def __init__(self, out_ch, base, mults, blocks, z_ch, time_down, norm="channel", shortcut=False):
        super().__init__()
        ch = base * mults[-1]
        self.conv_in = CausalConv3d(z_ch, ch)
        # atalho: a cor que o latente pede para cada bloco vai direto para a saída
        self.short = nn.Conv3d(z_ch, out_ch, 1) if shortcut else None
        if self.short is not None:
            _init_shortcut(self.short, spread=False)
        self.short_up = ShortcutUp(2 ** sum(bool(t) for t in time_down), 2 ** (len(mults) - 1)) if shortcut else None
        self.mid = nn.Sequential(ResBlock3d(ch, ch, norm), ResBlock3d(ch, ch, norm))
        layers = []
        for i, m in reversed(list(enumerate(mults))):
            out = base * m
            for _ in range(blocks + 1):
                layers.append(ResBlock3d(ch, out, norm))
                ch = out
            if i > 0:
                layers.append(Up(ch, time=time_down[i - 1]))
        self.body = nn.Sequential(*layers)
        self.norm = make_norm(ch, norm)
        self.conv_out = CausalConv3d(ch, out_ch)

    def forward(self, z):
        out = self.conv_out(F.silu(self.norm(self.body(self.mid(self.conv_in(z))))))
        if self.short is None:
            return out
        return out + self.short_up(self.short(z))


class VideoVAE(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 64, mults=(1, 2, 4, 4), blocks: int = 2, z_ch: int = 16,
                 time_down=(True, True, False), scale: float = 1.0, shift: float = 0.0, norm: str = "channel",
                 shortcut: bool = False):
        super().__init__()
        assert len(time_down) == len(mults) - 1
        self.z_ch = z_ch
        self.norm_kind = norm
        self.shortcut = bool(shortcut)
        self.space_factor = 2 ** (len(mults) - 1)
        self.time_factor = 2 ** sum(bool(t) for t in time_down)
        self.encoder = Encoder(in_ch, base, mults, blocks, z_ch, time_down, norm, shortcut)
        self.decoder = Decoder(in_ch, base, mults, blocks, z_ch, time_down, norm, shortcut)
        # normalização dos latentes para o DiT (calculada depois do treino do VAE)
        self.register_buffer("latent_scale", torch.tensor(float(scale)))
        self.register_buffer("latent_shift", torch.tensor(float(shift)))

    def valid_frames(self, t: int) -> bool:
        return (t - 1) % self.time_factor == 0

    def latent_frames(self, t: int) -> int:
        return (t - 1) // self.time_factor + 1

    def encode(self, x, sample: bool = True):
        """x [B,3,T,H,W] em [-1,1] -> (z, média, logvar)."""
        if not self.valid_frames(x.shape[2]):
            raise ValueError(f"o vídeo precisa ter 1 + {self.time_factor}k quadros (recebeu {x.shape[2]})")
        if x.shape[-1] % self.space_factor or x.shape[-2] % self.space_factor:
            raise ValueError(f"altura e largura precisam ser múltiplos de {self.space_factor}")
        mean, logvar = self.encoder(x).chunk(2, dim=1)
        logvar = logvar.clamp(-30.0, 20.0)
        z = mean + torch.randn_like(mean) * torch.exp(0.5 * logvar) if sample else mean
        return z, mean, logvar

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x, sample: bool = True):
        z, mean, logvar = self.encode(x, sample)
        return self.decode(z), mean, logvar

    # latentes normalizados que o DiT usa
    def to_latent(self, x):
        _, mean, _ = self.encode(x, sample=False)
        return (mean - self.latent_shift) * self.latent_scale

    def from_latent(self, z):
        return self.decode(z / self.latent_scale + self.latent_shift)

    @contextmanager
    def streaming(self):
        """Liga a decodificação em fluxo: cada chamada de from_latent continua a anterior.

        Os quadros saem iguais aos de decodificar tudo de uma vez, com muito
        menos memória de vídeo. É assim que saem episódios de vários minutos.
        """
        mods = [m for m in self.decoder.modules() if isinstance(m, (CausalConv3d, Up, ShortcutUp))]

        def reset(on: bool):
            for m in mods:
                m.stream = on
                if isinstance(m, CausalConv3d):
                    m.cache = None
                else:
                    m.started = False

        reset(True)
        try:
            yield self.from_latent
        finally:
            reset(False)

    @torch.no_grad()
    def decode_chunked(self, z, chunk: int = 4):
        """Decodifica um latente longo em pedaços de `chunk` quadros, com memória causal."""
        with self.streaming() as dec:
            return torch.cat([dec(z[:, :, i:i + chunk]) for i in range(0, z.shape[2], chunk)], dim=2)

    @torch.no_grad()
    def iter_decode(self, z, chunk: int = 4):
        """Igual a decode_chunked, mas entrega os quadros pedaço por pedaço (para gravar direto no FFmpeg)."""
        with self.streaming() as dec:
            for i in range(0, z.shape[2], chunk):
                yield dec(z[:, :, i:i + chunk])


def vae_loss(recon, x, mean, logvar, kl_weight: float = 1e-6):
    """Perda do VAE: L1 + KL. 'cor' (só para o log) é o erro de cor, sem o de brilho."""
    err = recon - x
    rec = err.abs().mean()
    kl = 0.5 * (mean.pow(2) + logvar.exp() - 1.0 - logvar).mean()
    color = (err - err.mean(1, keepdim=True)).abs().mean()
    return rec + kl_weight * kl, {"rec": rec.detach(), "kl": kl.detach(), "cor": color.detach()}
