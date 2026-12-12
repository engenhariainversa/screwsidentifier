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
- **Classificação só pela forma:** por padrão, área, perímetro e diâmetro ficam de fora, então o resultado não depende da distância da câmera.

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
| Otsu em cinza | Fundo de alto contraste em brilho (peça metálica sobre papel preto). |
| Fixo / Adaptativo | Ajuste manual, para iluminação controlada. |

### Features extraídas do contorno

| Feature | Descrição |
| --- | --- |
| `circularidade` | 4πA/P², vale 1 para um círculo |
| `razao_aspecto` | lado menor / lado maior do retângulo mínimo rotacionado |
| `extensao` | área / área do retângulo mínimo |
| `solidez` | área / área do fecho convexo |
| `num_furos`, `razao_area_furos` | contornos internos (porca e arruela têm furo, parafuso não) |
| `hu1` … `hu7` | momentos de Hu (invariantes a translação, rotação e escala), em `-log10(\|h\| + 1e-12)` |
| `area`, `perimetro`, `diametro_equivalente` | tamanho em px; só entram com a chave "Usar tamanho como feature" ligada |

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
