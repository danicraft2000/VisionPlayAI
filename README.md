# VisionPlay Beta · v0.5.0 "Início da História"

Streaming com canais de TV 24 horas gerados por IA. É um projeto **Beta, independente e não oficial**.

- **VisionPlay** é onde se assiste: canais ao vivo, episódios, capítulos e matérias, chat ao vivo, Gostei, Salvar, Seguir o canal e notificações.
- **VisionStudio** é onde o dono do canal trabalha: cria o canal (personalização, referências e instruções), os programas, os comerciais e as chamadas.
- **VisionEngine** é a IA de vídeo, escrita do zero. Ela gera cada episódio **2 horas antes de ir ao ar**.

> Inspirado na experiência de plataformas de vídeo e de TV, com visual e marca próprios. Não tem relação com YouTube, Globoplay ou qualquer emissora. Os canais de demonstração e a programação deles são fictícios.

## O que tem neste repositório

| Pasta | O que é |
|---|---|
| `docs/` | O site VisionPlay + VisionStudio (HTML, CSS e JavaScript puros). É publicado no GitHub Pages. |
| `visionengine/` | O motor de IA: Python + PyTorch, kernels Triton, extensão C++/CUDA, SafeTensors e tokenizer próprios, FFmpeg. |
| `configs/` | YAML: planos, antifraude, gêneros, tamanhos de modelo e receitas de treino por GPU. |
| `schemas/` | JSON Schema do pacote do canal (exportado pelo VisionStudio) e do manifesto de clipes. |
| `tests/` | Testes automáticos (`pytest`). Alguns comparam o Python direto com o JavaScript do site. |
| `scripts/` | `sync_acervo.js` (copia o acervo de pautas do site para o motor) e `check_cuda_compile.sh`. |

## O site

Abra `docs/index.html` no navegador. Funciona até sem servidor.

- Os vídeos do site são animações desenhadas pelo próprio navegador. Elas ficam no lugar dos vídeos de verdade até a IA estar treinada.
- Os dados (canal, programas, créditos, curtidas) ficam no navegador.
- Os pagamentos estão **desligados** no Beta. Dá para simular qualquer plano.
- Para usar o canal na IA: VisionStudio → **Studio IA** → baixar `canal-<endereço>.json`. Essa tela também mostra os comandos prontos para o seu canal.

### Publicar no GitHub Pages

1. No GitHub, abra o repositório → **Settings** → **Pages**.
2. Em *Build and deployment*, escolha **Deploy from a branch**.
3. Escolha o branch (hoje `claude/confident-clarke-hmc4i8`, ou `main` quando juntar), a pasta **`/docs`**, e clique em **Save**.
4. Em um ou dois minutos o site abre em `https://danicraft2000.github.io/VisionPlayAI/`.

## O motor (VisionEngine)

```
canal-<endereço>.json (VisionStudio)
   │  validate · schedule · rundown        ← mesma grade e mesmos episódios do site
   ▼
espelho do episódio: matérias, blocos, capítulos, intervalos (comerciais e chamadas)
   │  um "plano" por segmento: prompt + gênero + canal
   ▼
tokenizer BPE → encoder de texto → DiT de vídeo (rectified flow, RoPE 3D, adaLN-Zero, LoRA do canal)
   ▼
VAE 3D causal (decodifica em fluxo) → FFmpeg → MP4 + HLS (index.m3u8) → grade do dia
   ▲
worker 24 h: gera cada episódio 2 h antes · confere créditos · sem créditos, entra reprise
```

| Parte | Arquivo |
|---|---|
| VAE 3D causal (8× no espaço, 4× no tempo, 1 + 4k quadros) com atalho de cor (como no DC-AE) + discriminador PatchGAN | `models/vae.py`, `models/discriminator.py` |
| DiT de vídeo: patches (1,2,2), adaLN-Zero, RoPE 3D, QK-norm, atenção cruzada, gênero e canal | `models/dit.py`, `models/layers.py` |
| Rectified flow: t logit-normal, Euler/Heun, CFG, quadros de contexto | `diffusion/flow.py` |
| Kernels Triton (RMSNorm, LayerNorm + modulação) e C++/CUDA (RoPE, SwiGLU) | `kernels/`, `csrc/` |
| SafeTensors, tokenizer BPE e validador de JSON Schema, escritos do zero | `safetensors_io.py`, `tokenizer.py`, `jsonschema_lite.py` |
| Treino do VAE, do DiT e LoRA por canal, com retomada | `train/` |
| Gerador de vídeos longos (janelas com contexto, corte seco por plano) | `pipeline.py` |
| Canal: pacote, espelho, grade 24 h e worker | `channel/` |
| Créditos e antifraude (registro encadeado por SHA-256) | `credits.py`, `configs/plans.yaml`, `configs/fraud.yaml` |

## Começo rápido

Precisa de **Python 3.10+** e do **FFmpeg**: no Windows, `winget install Gyan.FFmpeg`; no Ubuntu/WSL, `sudo apt install ffmpeg`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/WSL: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # PyTorch com CUDA (NVIDIA)
pip install -r requirements.txt

python -m visionengine gpu      # descobre a sua GPU e diz qual configuração usar
python -m visionengine smoke    # teste completo em poucos minutos, até na CPU
```

O `smoke` passa pelo caminho inteiro com modelos minúsculos e dados sintéticos:
1. treina o VAE e o DiT;
2. gera um vídeo de 3 planos em MP4 + HLS;
3. faz o LoRA de um canal;
4. liga o worker, que gera um episódio de 5 minutos e grava a grade.

O vídeo de um teste assim sai só com rabiscos. O objetivo é provar que tudo funciona.

### Qual é a minha GPU?

- **Windows:** Gerenciador de Tarefas (Ctrl+Shift+Esc) → **Desempenho** → **GPU**. O modelo aparece no canto de cima, e a memória em "Memória dedicada da GPU".
- **Qualquer sistema:** `nvidia-smi` no terminal.
- O comando `python -m visionengine gpu` faz isso sozinho e recomenda a configuração:

| Memória da GPU | Configuração | Treina em |
|---|---|---|
| sem GPU NVIDIA | `smoke_cpu.yaml` | só o teste |
| menos de 6 GB | `*_gpu8gb.yaml` com batch 1 e tamanho menor | 192×112 |
| 6 a 10 GB | `vae_gpu8gb.yaml` + `dit_gpu8gb.yaml` | 256×144, com saída ampliada para 480p |
| 10 a 20 GB | `vae_gpu12gb.yaml` + `dit_gpu12gb.yaml` | 512×288 |
| 20 GB ou mais | `vae_gpu24gb.yaml` + `dit_gpu24gb.yaml` | 848×480 |

No Windows, os kernels Triton rodam melhor no **WSL2 (Ubuntu)**. No Windows puro o motor usa os kernels em PyTorch ou a extensão C++/CUDA, que precisa do Visual Studio Build Tools. O resultado é o mesmo; só muda a velocidade.

## Do zero ao canal no ar

```bash
# 1. Conferir o pacote do canal (baixado no Studio IA)
python -m visionengine validate canal-meucanal.json
python -m visionengine schedule canal-meucanal.json --days 2
python -m visionengine rundown canal-meucanal.json --prompts
python -m visionengine credits --plan pro --simulate canal-meucanal.json

# 2. Juntar as referências (só vídeos próprios, licenciados ou Creative Commons)
python -m visionengine manifest videos/telejornal --license own --genre telejornal --out dados/manifest.json
python -m visionengine manifest videos/esportes --license cc-by --genre esportes --out dados/manifest.json --append

# 3. Treinar o VAE e depois o DiT (troque gpu8gb pela configuração do comando gpu)
python -m visionengine train-vae --config configs/train/vae_gpu8gb.yaml --set data.source=manifest
python -m visionengine train-dit --config configs/train/dit_gpu8gb.yaml --set data.source=manifest

# 4. Ajuste fino do canal (LoRA) com os clipes do próprio canal: aprende o estilo, as instruções e as referências dele
python -m visionengine manifest videos/meucanal --license own --genre telejornal --channel meucanal --out dados/canal-meucanal.json
python -m visionengine train-dit --config configs/train/dit_gpu8gb.yaml --channel canal-meucanal.json --set data.source=manifest --set data.manifest=dados/canal-meucanal.json

# 5. Ligar o worker 24 horas
python -m visionengine worker canal-meucanal.json --dry-run --once     # simula, sem gastar
python -m visionengine worker canal-meucanal.json --model runs/canal-meucanal
```

- **Progresso:** treino e geração mostram `XX% pronto · passos feitos N de M, faltam K · ETA`.
- **Parar e continuar:** se parar (Ctrl+C, queda de luz), rode o mesmo comando com `--resume`. O treino continua do último salvamento.
- **Começar sem vídeos:** sem o `--set data.source=manifest`, o treino usa clipes sintéticos. Serve para testar a GPU antes de juntar as referências.
- **Treinar sempre:** quanto mais referências e mais passos, melhor fica. Junte clipes novos ao manifesto com `--append` e rode o treino com `--resume`.
- **Expectativa:** um modelo treinado do zero num PC de casa leva dias e não chega à qualidade de serviços comerciais. Ele melhora com o tempo, os dados e a GPU.
- **Saídas do worker:** `out/<canal>/<episódio>/` guarda `video.mp4`, `index.m3u8` (HLS), a miniatura e `episode.json`. A grade do dia fica em `grade-AAAAMMDD.json`.
- **Se a geração falhar** (memória da GPU, FFmpeg…), os créditos voltam e o worker tenta de novo, até 3 vezes.

## Receita cinema: treino com filmes de licença livre

Uma base pronta para a IA aprender imagem de cinema, sem depender dos seus vídeos. O comando `dataset cinema` baixa:

| Fonte | O que é | Licença |
|---|---|---|
| Blender Studio | Big Buck Bunny, Elephants Dream, Sintel, Tears of Steel, Cosmos Laundromat | CC BY |
| NASA | Terra vista do espaço, Marte, lançamentos, o Sol | domínio público |
| Acervo Prelinger (Internet Archive) | filmes antigos das décadas de 1930 a 1950 | domínio público |
| Wikimedia Commons | imagens aéreas, paisagens, mar, cachoeiras | CC BY, CC BY-SA, CC0 |

A licença de cada vídeo é conferida na própria fonte (NC, ND e GFDL ficam de fora). Autor, licença e link ficam em `dados/cinema/CREDITOS.md`.

```bash
# 1. Baixar e preparar a base (~2,5 GB): cortes de cena, tarjas pretas e legendas
python -m visionengine dataset cinema

# 2. Sem GPU (só CPU): primeiro treino, em etapas de ~25 minutos
python -m visionengine train-vae --config configs/train/cinema_vae_cpu.yaml --stop-at 1500
python -m visionengine train-vae --config configs/train/cinema_vae_cpu.yaml --resume      # repita até 100%
python -m visionengine train-dit --config configs/train/cinema_dit_cpu.yaml --stop-at 1000
python -m visionengine train-dit --config configs/train/cinema_dit_cpu.yaml --resume      # repita até 100%

# 3. Na GPU de 8 GB: continua dos pesos da CPU, em resolução maior (384x160)
python -m visionengine train-vae --config configs/train/cinema_vae_gpu8gb.yaml --init runs/cinema_vae_cpu
python -m visionengine train-dit --config configs/train/cinema_dit_gpu8gb.yaml --init runs/cinema_dit_cpu

# 4. Gerar: em 480p o quadro 2,4:1 ganha tarjas pretas, e o FFmpeg grava a 24 qps
python -m visionengine generate --model runs/cinema_dit_gpu8gb --genre entretenimento \
  --prompt "cinematográfico, cena clara, tons quentes, câmera panorâmica para a direita; animação 3D, fantasia"
```

O que a preparação faz em cada vídeo, com FFmpeg e numpy:
- **Tarjas pretas:** acha as faixas (cinema dentro de 16:9, ou 4:3 dentro de 16:9) e recorta. A IA aprende a imagem, não as faixas.
- **Cortes de cena:** um clipe de treino nunca mistura duas cenas. Telas pretas e quadros lisos ficam de fora. Cenas longas viram pedaços de até 10 segundos.
- **Legendas em português**, medidas na imagem: luz (cena escura, meia-luz, cena clara), contraste, cor (preto e branco, tons quentes, tons frios, cores vivas) e câmera (parada, panorâmica, subindo, descendo). No fim entram o tipo de filme e o título. Exemplo: *"cinematográfico, cena escura, câmera parada, formato widescreen de cinema; animação 3D, fantasia; Cosmos Laundromat"*.
- **Peso por fonte:** a Blender e a Wikimedia são as mais "de cinema" e entram 3 vezes no sorteio. Os filmes antigos do Prelinger entram com 60% das cenas.

Detalhes da receita:
- **Quadro de cinema 2,4:1:** 192x80 na CPU, 384x160 na GPU de 8 GB, 576x240 na de 12 GB e 768x320 na de 24 GB. Vídeos 4:3 são cortados em altura, cada vez numa posição.
- **Em etapas:** `--stop-at N` salva no passo N. O mesmo comando com `--resume` continua com o mesmo plano de taxa de aprendizado.
- **`--init PASTA`:** começa dos pesos de outro treino. O VAE é convolucional e o DiT usa RoPE, então pesos treinados em 192x80 servem de partida para 384x160. Só vale para o mesmo tamanho de modelo: a CPU e a GPU de 8 GB usam `vae_small` e `dit_small`. As de 12 e 24 GB usam modelos maiores e treinam do zero.
- **VAE com atalho de cor:** no primeiro treino na CPU o VAE aprendia a forma das cenas e devolvia tudo cinza. Eram dois problemas. A normalização apagava a cor média de cada quadro: agora ela é feita pixel a pixel (`vae.norm: channel`). E o modelo ficava preso num "equilíbrio cinza", em que o codificador não guardava a cor porque o decodificador não a usava. Agora a média de cada bloco (8x8 pixels e 4 quadros) vai direto para o latente e volta somada à saída, ampliada de forma suave (`vae.shortcut: true`, como no DC-AE). Com 500 passos, esse VAE erra metade do que o antigo errava com 2000, e com a cor certa. Treinos antigos, sem essas chaves, continuam abrindo como foram treinados.
- **Latentes guardados:** na CPU, o DiT treina com os clipes já codificados pelo VAE (`data.cache_latents`). Cada clipe passa uma vez pelo VAE, em vez de uma vez por passo.
- **bf16 na CPU:** processadores com bf16 nativo (Intel com AMX, AMD Zen 4) treinam cerca de 2 vezes mais rápido. O motor detecta sozinho.
- **Wikimedia:** ela pede um contato no User-Agent e recusa quem não tem (erro 429). Na sua máquina, defina `VISIONENGINE_CONTACT` com seu e-mail ou site antes de baixar. O contato só entra se você definir.

### Primeiro treino na nuvem (sem GPU)

O primeiro treino de verdade rodou numa máquina na nuvem só com CPU: 4 núcleos Intel Xeon com bf16 (AMX), 15 GB de memória e nenhuma GPU. A base foi a do `dataset cinema`: 67 vídeos, 4261 cenas, 8,3 horas.

| Etapa | Modelo | Passos | Tempo | Resultado |
|---|---|---|---|---|
| VAE | `vae_small`, 192x80 | 6000 (lote 2) | 1h50 | erro médio por pixel (L1) de 0,069 nos últimos 500 passos, com a cor certa. O primeiro VAE, sem as correções de cor, parou em 0,164 |
| Latentes | — | 9698 clipes (2 por cena) | 1h | 186 MB, cada clipe passa uma vez pelo VAE |
| DiT | `dit_small` (38,5 M) + texto (3,7 M), 17 quadros | 8000 (lote 8) | 2h05 | loss de 0,667 nos primeiros 1000 passos e 0,273 nos últimos 1000 |

O que esse primeiro modelo já faz e o que ainda não faz:
- **Segue a legenda na luz, na cor e na composição:** "o Sol visto por um telescópio espacial" sai como uma bola vermelha e laranja no fundo preto, "a Terra vista da estação espacial" sai azul com nuvens, "preto e branco" sai cinza e "pôr do sol" sai com céu laranja sobre o horizonte.
- **A cena se mantém por 4 segundos:** cada janela continua a anterior (2 quadros latentes de contexto), sem trocar de cena no meio.
- **Ainda não forma objetos nítidos:** as texturas saem manchadas e não dá para reconhecer personagens. Isso pede muito mais passos e resolução maior, que é o trabalho da GPU.
- **Guia (CFG) 2,5:** com 4,5, um modelo novo assim deixa as cenas escuras totalmente pretas. Use `--cfg 2.5` no `generate` até o modelo amadurecer. A receita já grava as amostras do treino com 2,5 (`train.sample_cfg`).
- **Sem discriminador na CPU:** com lote 2, o discriminador do VAE quase não aprendeu. Ligado no passo 4500, ele aumentou o erro em 20% e puxou a cor para o roxo, sem ganhar nitidez. Por isso a receita da CPU usa `gan_weight: 0`. A da GPU de 8 GB ainda liga o discriminador no passo 15000. Se ali o erro subir ou a cor mudar, desligue com `--set train.gan_weight=0`.
- **Nada pesado junto com o treino:** na CPU, outro programa disputando os núcleos deixa o treino várias vezes mais lento.

```bash
# Gerar com o modelo da CPU (troque pela pasta do seu treino)
python -m visionengine generate --model runs/cinema_dit_cpu --cfg 2.5 --genre documentario \
  --prompt "cinematográfico, cena escura, tons quentes, cores vivas, câmera parada; o Sol visto por um telescópio espacial" \
  --out sol.mp4
```

## Planos e créditos (Beta)

1 crédito = 10 segundos de vídeo em 480p. O 720p custa o dobro. Os pagamentos estão desligados no Beta.

| Plano | Preço | Créditos | Janela de uso | Teto por janela | Emergência | Canais / programas |
|---|---|---|---|---|---|---|
| Free | Grátis | 60 por mês | 10 h | 30 | 5 por semana | 1 / 3 (480p) |
| Plus | R$ 24,90/mês | 400 por semana | 8 h | 120 | 40 por semana | 1 / 10 (720p) |
| Pro | R$ 59,90/mês | 1.200 por semana | 6 h | 300 | 120 por semana | 3 / 30 (720p) |
| Studio | R$ 199,90/mês | 4.000 por semana | 5 h | 800 | 400 por semana | 10 / 100 (720p) |

- **Janela de uso:** cada janela de 5 a 10 horas tem um teto, mesmo com saldo. Ao passar o tempo, ela renova.
- **Emergência:** cobre o que passa do saldo ou da janela e renova toda segunda-feira.
- **Episódio acima do teto da janela:** nunca é gerado. O `validate` e o `credits --simulate` avisam antes.

### Antifraude

As regras estão em `configs/fraud.yaml`:
- uma conta Free por pessoa e por dispositivo;
- e-mails descartáveis recusados;
- créditos pessoais, que não se transferem nem acumulam;
- teto por janela;
- troca de plano só a cada 5 minutos;
- limite de gasto por minuto (contra robôs);
- conta paga sem compartilhamento;
- cupons de uso único;
- estorno fraudulento cancela o plano.

Todo movimento de crédito entra num **registro encadeado por SHA-256**. Se alguém mexer no arquivo, os créditos congelam. Confira com `python -m visionengine credits --ledger out/<canal>/credits.json`.

No site, sem servidor, as regras são demonstração. A proteção de verdade, com contas e pagamentos, precisa do servidor da v0.8.

## Referências e licenças

A IA só treina com material que você pode usar: **vídeos próprios, licenciados, Creative Commons ou domínio público**.
- O `manifest` recusa licenças como "gravei da TV" ou "baixei da internet".
- O treino deixa de fora qualquer item sem licença aceita.
- No VisionStudio, cada referência tem um campo de licença.

## Kernels e CUDA

- `VISIONENGINE_KERNELS=auto|torch|triton|cuda` escolhe os kernels. No `auto`, usa o mais rápido disponível e cai para PyTorch se faltar algo.
- `python -m visionengine kernels --build` compila a extensão C++/CUDA. `python -m visionengine kernels` mostra o que está ativo.
- `scripts/check_cuda_compile.sh` confere se o CUDA compila para sm_75, sm_80, sm_86 e sm_89, mesmo sem GPU.

## Testes

```bash
pytest                 # tudo, incluindo o teste completo (cerca de 3 minutos na CPU)
pytest -m "not slow"   # só os rápidos
```

Os testes comparam o motor com o JavaScript do site:
- o gerador aleatório e o SHA-256;
- os planos e a renovação mensal;
- os episódios e as grades de 12 dias.

Eles também cobrem:
- o SafeTensors (lido também pela biblioteca oficial);
- os kernels contra a matemática de referência;
- o VAE causal e a decodificação em fluxo exata;
- o worker (créditos, reprise, nova tentativa e devolução);
- a receita cinema (licenças das fontes, tarjas, cortes de cena, legendas, treino em etapas e `--init`);
- as regras de página do site.

## Próximas versões

- **v0.6:** locução (TTS), trilha e vinhetas no áudio dos episódios.
- **v0.7:** canal ao vivo contínuo em HLS (uma playlist rolando 24 horas) e o site tocando os vídeos gerados.
- **v0.8:** servidor com contas, antifraude no servidor e pagamentos (ainda desligados até o lançamento).
- **v1.0:** treino em janelas deslizantes sobre vídeos longos, modelo maior e lançamento.

---

VisionPlay Beta v0.5.0 · projeto independente e não oficial.
