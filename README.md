# Screws Identifier

Classificação de peças (parafuso, porca, arruela…) **em tempo real** a partir de uma câmera USB, com visão computacional clássica (OpenCV) e classificadores do scikit-learn. Atividade da disciplina *Tópicos em Inteligência Artificial* (SENAI).

![Tela do Screws Identifier: câmera com seis peças identificadas na ROI, painel de resultado e setup](docs/screenshot.png)

Para cada frame, o sistema segue o pipeline pedido na atividade:

1. **Escolher o modelo e ler a ROI** (região de interesse, ajustável arrastando sobre o vídeo).
2. **A cada frame: recortar a ROI, segmentar e achar o maior contorno.**
3. **Descartar peças pequenas demais ou cortadas pela borda da ROI.**
4. **Extrair as features, padronizar (`StandardScaler`) e classificar.**

Além do pipeline pedido, o sistema traz algumas extensões, cada uma com uma chave no Setup:

- **Vários objetos na ROI:** cada contorno é avaliado e classificado separadamente. Desligada, a chave volta ao modo do enunciado, que usa só o maior contorno.
- **Rejeição de formas desconhecidas:** se a peça estiver longe de todos os exemplos do dataset, ou se a confiança ficar abaixo do mínimo, ela aparece como *"Encontrado, mas não identificado"*.
- **Sem depender da distância:** por padrão, área, perímetro e diâmetro ficam de fora, então o resultado não muda com a altura da câmera.
- **Cor, textura e frisos:** além da silhueta, o modelo mede o que há dentro da peça (material, reflexos, rosca). Veja [Features](#features).

| Status | Cor no vídeo | Significado |
| --- | --- | --- |
| identificado | 🟢 verde | peça válida e confiança ≥ mínimo, mostra a classe e a % |
| não identificado | 🟡 âmbar | peça válida, mas com confiança baixa ou forma fora do dataset |
| pequena demais | 🟠 laranja | área do contorno menor que `min_area` |
| cortada pela borda | 🔴 vermelho | o contorno encosta na borda da ROI |

## Estrutura

```
screwsindetifier/
├── backend/                 # Python: FastAPI + OpenCV + scikit-learn
│   ├── app/
│   │   ├── config.py        # configuração persistida em backend/config.json
│   │   ├── vision.py        # ROI, segmentação, contornos, filtros e features
│   │   ├── dataset.py       # dataset local, upload em lote (inclusive HEIC)
│   │   ├── classifier.py    # StandardScaler + modelo, validação cruzada, detecção de novidade
│   │   ├── overlay.py       # desenho do contorno destacado e das etiquetas (com acentos)
│   │   ├── engine.py        # thread da câmera USB: captura → pipeline → frames anotados
│   │   └── server.py        # API HTTP, stream MJPEG e WebSocket
│   ├── tests/               # testes do pipeline com peças sintéticas
│   └── requirements.txt
├── web/                     # Next.js (SPA) rodando local
│   └── src/
│       ├── app/page.tsx     # abas Ao vivo (Câmera | Resultado | Setup), Dataset e Treino
│       ├── components/      # LiveView (ROI editável), CameraPicker, ResultPanel, SettingsPanel, DatasetPanel, TrainPanel
│       └── lib/             # cliente da API e estabilização temporal do resultado
├── mobile/                  # app React Native (Expo): câmera do celular → backend na rede local
│   ├── App.tsx              # abre direto na câmera, ROI, contornos e contagem
│   └── src/                 # cliente da API, laço de detecção, geometria e componentes
├── dataset/                 # imagens locais: dataset/<classe>/*.png
├── models/                  # modelos treinados (.joblib, fora do git)
├── docs/                    # imagens do README
├── start.sh                 # sobe backend + front e abre o navegador
└── Makefile
```

### Segmentação

| Modo | Quando usar |
| --- | --- |
| **Diferença do fundo (cor)**, o padrão | Estima a cor do fundo pela borda da ROI e marca o que tem cor diferente. Funciona com peças mais claras, mais escuras ou de outra cor que o fundo, como uma porca prateada sobre papel amarelo, que em cinza tem o mesmo brilho do papel. |
| **Fundo amarelo (papel)**, recomendado para o dataset atual | Converte para HSV (`cv2.cvtColor`) e marca como fundo o que está na faixa do papel (H 17–29, S ≥ 100, calibrada nas fotos do dataset). O brilho de cada pixel é comparado com o do papel ao redor, o que corrige luz desigual. Uma região mais escura que o papel e mais alaranjada vira peça (parafuso dourado); a sombra, que escurece sem mudar o matiz, continua sendo fundo. |
| Otsu em cinza | Fundo de alto contraste em brilho (peça metálica sobre papel preto). |
| Fixo / Adaptativo | Ajuste manual, para iluminação controlada. |

### Features

Cada peça vira um vetor de **24 números**. Por padrão o modelo usa **21**: os três de tamanho ficam de fora (veja abaixo). Antes do classificador, todas passam por um `StandardScaler`, para que nenhuma domine só por ter escala maior (a área está na casa dos milhares de pixels, a circularidade vai de 0 a 1).

#### Forma: medidas na silhueta (máscara do contorno)

São a base pedida na atividade. Olham só o contorno preto e branco, por isso não dependem de cor nem de iluminação, desde que a segmentação saia boa.

| Feature | O que é | Por que usamos |
| --- | --- | --- |
| `circularidade` | 4π·área / perímetro². Vale 1 para um círculo e cai para formas alongadas ou recortadas | Separa o que é redondo (arruela) do que tem cantos (porca, ~0,8–0,9) e do que é comprido (parafuso, perto de 0,3) |
| `razao_aspecto` | lado menor / lado maior do retângulo mínimo **rotacionado** | Mede o quanto a peça é alongada sem depender do ângulo: parafuso ≈ 0,2, porca e arruela ≈ 1 |
| `extensao` | área / área desse retângulo | Quanto da caixa a peça preenche: um hexágono preenche mais que um círculo, e um parafuso com cabeça preenche menos que uma barra |
| `solidez` | área / área do fecho convexo | Mede reentrâncias. A transição haste/cabeça do parafuso e cantos irregulares baixam a solidez; arruela e porca ficam perto de 1 |
| `num_furos` | quantidade de contornos internos (furos) | A diferença mais direta: porca e arruela têm furo, parafuso não |
| `razao_area_furos` | área dos furos / área da peça | Porca e arruela têm furo, mas o da arruela é proporcionalmente maior e a porca tem mais "parede". Usar a proporção, e não o tamanho, mantém a medida independente da distância |
| `hu1` … `hu7` | momentos de Hu, em `-log10(\|h\| + 1e-12)` | Descritores clássicos de forma, invariantes a posição, rotação e escala: resumem a distribuição da área de um jeito que as medidas acima não capturam. O log comprime a faixa (os valores brutos vão de 10⁻¹ a 10⁻²⁰) e o piso evita que valores ~0 em formas simétricas virem ruído |
| `area`, `perimetro`, `diametro_equivalente` | tamanho em pixels | **Fora do modelo por padrão** (chave "Usar tamanho como feature"): o tamanho em pixels muda com a distância da câmera, e um parafuso curto e um longo continuam sendo parafuso. Ligue só se a câmera ficar sempre na mesma altura e o tamanho fizer parte da classe (ex.: M6 × M8) |

#### Aparência: medidas na imagem, dentro do contorno

A silhueta sozinha confunde objetos com a mesma forma: o case de um fone parece uma porca, uma arruela pequena vista de longe parece uma porca. Estas features olham os pixels **dentro** da peça (sem os furos e sem 2 px de borda, onde a cor mistura com o fundo). Controladas pela chave "Usar cor, textura e frisos", ligada por padrão.

| Feature | O que é | Por que usamos |
| --- | --- | --- |
| `cor_saturacao` | saturação média em HSV (0–1) | Aço e zinco são cinza (saturação baixa). Peças douradas e objetos coloridos têm saturação alta. Separa material, não forma |
| `cor_brilho_relativo` | brilho médio da peça / brilho do fundo ao redor | Comparar com o fundo da própria foto (e não usar um valor absoluto) cancela a variação de luz. Metal fica em ~0,5–0,6 do papel; plástico branco fica perto de 1 |
| `cor_contraste` | desvio-padrão do brilho / brilho médio | Metal reflete: tem pontos claros e escuros lado a lado. Plástico fosco é uniforme. Foi uma das features mais úteis para a classe `outro` |
| `textura_bordas` | fração de pixels de borda (Canny) dentro da peça | Rosca, faces e cantos de porca geram muitas bordas internas; uma arruela lisa gera poucas |
| `textura_gradiente` | gradiente médio (Sobel) / brilho médio | Mede o quanto a superfície "varia" de um pixel para o vizinho. É dividido pelo brilho para não depender da exposição |
| `textura_lbp` | entropia (0–1) do histograma de LBP uniforme (8 vizinhos) | LBP descreve o padrão local de claro/escuro em volta de cada pixel. Superfície lisa repete poucos padrões (entropia baixa); superfície usinada ou rosqueada mistura muitos (entropia alta) |
| `frisos_brilho` | força do maior pico periódico (FFT) do brilho ao longo do eixo maior da peça | A rosca forma faixas claras e escuras em intervalos regulares ao longo da haste. A FFT mede essa regularidade: um pino liso não tem pico |
| `frisos_contorno` | o mesmo, na largura da peça ao longo do eixo | A rosca também deixa a borda serrilhada: a largura sobe e desce a cada filete |

Na validação separada por sessão de captura (fotos da mesma rajada não caem no treino e no teste ao mesmo tempo), somar as features de aparência às de forma subiu o k-NN de 90,6% para 97,2%. A maior melhora foi em separar objetos que não são peça (classe `outro`). As que mais pesam no Random Forest são circularidade, solidez, contraste interno, gradiente, brilho relativo, `hu1`, razão de aspecto e saturação. **Os frisos ainda contribuem pouco** com a webcam a 1280×720, porque a haste do parafuso tem uns 15 px de largura e os filetes quase não aparecem. Eles devem ajudar com a câmera mais perto ou com as fotos do celular.

### Detecção de formas desconhecidas

No treino, guardamos as amostras padronizadas e o "raio de cobertura" do dataset: 1,25× o percentil 99 da distância de cada amostra até a vizinha mais próxima. Ao vivo, a distância da peça até o exemplo mais próximo é dividida por esse raio. Acima da **tolerância** (padrão 2×), a peça é marcada como desconhecida. Assim, uma caneta não vira "arruela 60%" só porque o k-NN sempre escolhe alguma classe.

## Como rodar

Pré-requisitos: **Python 3.11+**, **Node 20+** e **pnpm**.

```bash
./start.sh
```

O script cria o `.venv`, instala as dependências que faltarem, sobe o backend em `http://127.0.0.1:8787` e o front em `http://localhost:3000`, e abre o navegador.

Para rodar separadamente:

```bash
make setup     # uma vez
make backend   # terminal 1 (API em 127.0.0.1:8787)
make web       # terminal 2 (front em localhost:3000)
make test      # testes do pipeline
```

> **macOS:** na primeira execução, o sistema pede permissão de câmera para o Terminal (ou iTerm/VS Code). Se negar sem querer, libere em *Ajustes do Sistema → Privacidade e Segurança → Câmera* e rode de novo.

### App mobile (Android)

<img src="docs/mobile.jpg" alt="App no celular: câmera sobre papel amarelo com parafuso, porca e duas arruelas contornados e identificados, contagem embaixo" width="320" align="right">

O app em `mobile/` abre direto na câmera do celular e reconhece as peças com o **modelo ativo treinado na web**. Ele tira fotos em sequência (≈ 3 a 4 por segundo) e manda cada uma para `POST /api/detect/raw`. O backend roda o mesmo pipeline do vídeo da web: ROI, segmentação, filtros, features e classificador, com as mesmas regras de confiança mínima e rejeição. O app desenha o contorno de cada peça, a etiqueta com a classe e a confiança e a contagem por classe.

**Pré-requisitos**

- **Android SDK** com `ANDROID_HOME` configurado (o Android Studio instala), **Java 17+** e **yarn**.
- Celular Android com **depuração USB** ativada (*Opções do desenvolvedor → Depuração USB*), ligado no computador pelo cabo. Confira com `adb devices`.
- Celular e computador **na mesma rede Wi-Fi**: o app fala com o backend pela rede local.
- Um **modelo treinado e ativo** na web (aba de treino), porque o app usa o modelo ativo.

**Passo a passo**

```bash
# 1. backend aberto na rede local (0.0.0.0:8787) + web
make lan

# 2. em outro terminal, só na primeira vez
cd mobile && yarn install

# 3. compila o build de debug, instala no celular e sobe o Metro (porta 8081)
yarn android
```

A primeira compilação leva alguns minutos; as próximas, segundos. Depois de instalado, com o Metro rodando (`yarn start`), mudanças no código JS aparecem no celular na hora, sem recompilar.

**Ensinar pelo celular:** toque no contorno (ou na etiqueta) de uma peça. A imagem congela, aparece o recorte da peça e você escolhe a categoria (ou digita uma nova) e toca em **Enviar**. O backend salva só o recorte da peça no dataset, igual ao "Capturar frame" da web. Depois, treine de novo na aba Treino para o modelo aprender.

**O que não é peça (classe `outro`):** o modelo só olha a forma do contorno, então um objeto qualquer (case de fone, tampa, caneta) pode "parecer" porca ou parafuso. Fotografe esses objetos e salve na categoria **outro**: ela é treinada como as demais, mas quando o modelo responde `outro` a etiqueta mostra **"Não é peça"** (cinza) e o objeto não entra na contagem. Quanto mais variados os exemplos (formatos, tamanhos, pedaços de objetos maiores), melhor.

**Como o app acha o backend**

- `yarn android` e `yarn start` descobrem o IP local do computador (`scripts/lan-ip.js`) e gravam `http://<ip>:8787` no app. `yarn api-url` mostra esse endereço.
- Para forçar outro endereço: `EXPO_PUBLIC_API_URL=http://192.168.0.10:8787 yarn android`.
- Também dá para trocar na ⚙︎ do app; o valor salvo ali tem prioridade.
- O badge do topo mostra o modelo, o fps e a latência. "Sem conexão" quer dizer que o celular não alcançou o backend: confira se os dois estão na mesma rede, se o backend subiu com `make lan` (e não `make backend`, que só escuta em `127.0.0.1`) e se o firewall do computador libera a porta 8787.

**Outras opções**

- `METRO_PORT=8091 yarn android` usa outra porta para o Metro.
- `yarn go` roda no **Expo Go**, sem build nativo.

**Dicas para uma boa detecção:** use um fundo liso e de cor contrastante (o papel amarelo da foto funciona bem), boa iluminação e as peças inteiras dentro do quadro amarelo. Peça encostada na borda do quadro aparece em vermelho como "cortada pela borda".

<br clear="right">

## Como usar

1. **Câmera:** clique no seletor do topo para ver a miniatura de cada câmera e escolher a USB.
2. **ROI:** arraste o quadrado amarelo para mover, puxe os cantos e bordas para redimensionar, ou arraste fora dele para desenhar uma nova. Confira a visão **Máscara**: as peças devem aparecer brancas e inteiras.
3. **Dataset:** na aba **Dataset**, escolha a classe (parafuso, porca, arruela, ou crie outra) e envie um **lote de imagens** (PNG, JPG, HEIC…). Também dá para clicar em **Capturar frame**. O botão **Limpar** apaga as imagens de uma classe ou de todas, com confirmação.
4. **Ensinar ao vivo:** com a peça na ROI, use o card **"Ensinar: esta peça é…"** na aba Ao vivo. Ele salva só o recorte daquela peça, mesmo com várias na ROI.
5. **Treino:** na aba **Treino**, escolha o modelo (k-NN, SVM, Random Forest, árvore, regressão logística ou MLP) e clique em **Treinar e ativar**. A tela mostra a acurácia por validação cruzada estratificada e a matriz de confusão.
6. Volte para **Ao vivo**: cada peça fica destacada no vídeo com a classe e a confiança. O painel Resultado mostra a contagem por classe, as probabilidades e as features.

### Dicas para um bom dataset

- Capture **todas as classes no mesmo fundo e na mesma altura da câmera** que serão usados na classificação. Um fundo uniforme e colorido, como papel amarelo, funciona bem com a segmentação por diferença de fundo.
- Use **uma peça por imagem** (o "Ensinar" já recorta automaticamente) e varie posição e rotação. Com 15 a 30 imagens por classe, os resultados já são bons.
- O treino recalcula as features de todas as imagens com a configuração atual. **Se mudar a segmentação ou a chave de tamanho, treine de novo.**

## API (backend)

| Método | Rota | Descrição |
| --- | --- | --- |
| GET | `/stream?view=annotated\|raw\|mask` | vídeo MJPEG |
| WS | `/ws` | resultado de cada frame: objetos, contagem, predição do objeto principal e fps |
| GET/PUT | `/api/config` | ROI, câmera, segmentação e regras de classificação |
| GET | `/api/cameras` | lista as câmeras, com miniatura em `/api/cameras/{i}/thumb.jpg` |
| GET/DELETE | `/api/dataset` | classes e contagem, ou limpeza (`?label=` para uma classe) |
| POST | `/api/dataset/upload` | upload em lote (`label` + `files[]`) |
| POST | `/api/dataset/capture` | salva o recorte de uma peça da ROI (`{name, object_id?}`) |
| POST | `/api/train` | treina `{model, activate}` |
| GET | `/api/models` / POST `/api/models/select` | lista e ativa modelos |
| POST | `/api/analyze` | roda o pipeline numa imagem enviada |
| POST | `/api/detect` | app mobile: foto + `roi` (JSON normalizado) → peças com contorno, etiqueta e contagem |
| POST | `/api/detect/raw` | igual, com o JPEG cru no corpo e `?roi=` na query (formato usado pelo app) |
| POST | `/api/dataset/capture/raw` | app mobile: JPEG cru + `?label=&roi=&bbox=` → salva o recorte da peça tocada no dataset |
