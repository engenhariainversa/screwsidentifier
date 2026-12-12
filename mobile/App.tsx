import { CameraView, useCameraPermissions } from 'expo-camera';
import { StatusBar } from 'expo-status-bar';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AppState, Platform, Pressable, StyleSheet, Text, View } from 'react-native';
import { SafeAreaProvider, useSafeAreaInsets } from 'react-native-safe-area-context';

import { type DetectedObject, labelOf } from './src/api';
import { type Capture, CaptureSheet } from './src/components/CaptureSheet';
import { DetectionOverlay } from './src/components/DetectionOverlay';
import { SettingsSheet } from './src/components/SettingsSheet';
import { type Size, coverTransform, roiViewRect, viewRectToRoi } from './src/geometry';
import { useDetectionLoop } from './src/useDetectionLoop';
import { useServerUrl } from './src/useServerUrl';

export default function App() {
  return (
    <SafeAreaProvider>
      <StatusBar style="light" />
      <Main />
    </SafeAreaProvider>
  );
}

/**
 * Escolhe a menor resolução de foto 4:3 com o maior lado ≥ 720 px. Tem que ser 4:3 como o
 * preview: a sobreposição assume que a foto e o preview mostram o mesmo enquadramento.
 * (No Pixel 9 a menor JPEG 4:3 é 1920×1440; a redução de peso vem da qualidade do JPEG.)
 */
const MIN_PICTURE_SIDE = 720;

function pickPictureSize(sizes: string[]): string | undefined {
  // iOS: os tamanhos são presets fixos. 640×480 é rápido, mas as peças ficam pequenas demais
  // para os parâmetros do Setup (em px da webcam 1280); 1280×720 reconhece.
  if (Platform.OS === 'ios') return sizes.includes('1280x720') ? '1280x720' : undefined;
  const parsed = sizes
    .map((s) => {
      const m = /^(\d+)x(\d+)$/.exec(s);
      if (!m) return null;
      const [a, b] = [+m[1], +m[2]];
      return { s, long: Math.max(a, b), ratio: Math.max(a, b) / Math.min(a, b) };
    })
    .filter((v): v is { s: string; long: number; ratio: number } => v !== null && v.long >= MIN_PICTURE_SIDE)
    .sort((a, b) => a.long - b.long);
  return (parsed.find((v) => Math.abs(v.ratio - 4 / 3) < 0.02) ?? parsed[0])?.s;
}

function Main() {
  const insets = useSafeAreaInsets();
  const [permission, requestPermission] = useCameraPermissions();
  const { url, setUrl } = useServerUrl();
  const camera = useRef<CameraView>(null);
  const [ready, setReady] = useState(false);
  const [pictureSize, setPictureSize] = useState<string>();
  const [view, setView] = useState<Size | null>(null);
  const [foreground, setForeground] = useState(AppState.currentState === 'active');
  const [settingsOpen, setSettingsOpen] = useState(false);

  useEffect(() => {
    const sub = AppState.addEventListener('change', (s) => setForeground(s === 'active'));
    return () => sub.remove();
  }, []);

  // Abre direto na câmera: pede a permissão logo na primeira abertura.
  useEffect(() => {
    if (permission && !permission.granted && permission.canAskAgain) requestPermission();
  }, [permission, requestPermission]);

  const onCameraReady = useCallback(async () => {
    setReady(true);
    try {
      const sizes = (await camera.current?.getAvailablePictureSizesAsync()) ?? [];
      setPictureSize((current) => current ?? pickPictureSize(sizes));
    } catch {}
  }, []);

  // Tamanho da última foto analisada (define como a foto se encaixa na tela).
  const [lastSize, setLastSize] = useState<Size | null>(null);
  const imageSize = lastSize;

  const roiRect = useMemo(() => (view ? roiViewRect(view) : { x: 0, y: 0, w: 0, h: 0 }), [view]);
  const cover = useMemo(() => (view ? coverTransform(view, imageSize ?? view) : null), [view, imageSize]);

  const getRoi = useCallback(() => {
    if (!view) return { x: 0, y: 0, w: 1, h: 1 };
    return viewRectToRoi(coverTransform(view, imageSize ?? view), roiRect);
  }, [view, imageSize, roiRect]);

  const [capture, setCapture] = useState<Capture | null>(null);

  const { result, error, fps, latency, timing, frameUri, frameOrientation, claimFrame, releaseFrame } = useDetectionLoop({
    camera,
    // pausa com a ⚙︎ ou a tela de salvar abertas (o preview e os contornos ficam no frame tocado)
    enabled: ready && foreground && !settingsOpen && !capture && !!view,
    apiUrl: url,
    getRoi,
  });

  const [rw, rh] = result?.image_size ?? [0, 0];
  if (rw && rh && (lastSize?.width !== rw || lastSize?.height !== rh)) {
    setLastSize({ width: rw, height: rh }); // ajuste de estado durante o render (padrão do React)
  }

  // Com a tela de salvar aberta, congela o preview para a imagem bater com o contorno tocado.
  const capturing = !!capture;
  useEffect(() => {
    const cam = camera.current;
    if (!cam || !ready) return;
    (capturing ? cam.pausePreview() : cam.resumePreview()).catch(() => {});
  }, [capturing, ready]);

  // Toque numa peça: fica com a foto desse frame e abre a tela para salvar no dataset.
  const selectObject = (object: DetectedObject) => {
    if (capture) return;
    const claimed = !!result && !!frameUri && claimFrame(frameUri);
    console.log('[capture] toque na peça', object.id, object.status, claimed ? 'foto ok' : 'sem foto');
    if (!result || !frameUri || !claimed) return;
    setCapture({ frameUri, orientation: frameOrientation, imageSize: result.image_size, roi: result.roi, object });
  };
  const closeCapture = () => {
    if (capture) releaseFrame(capture.frameUri);
    setCapture(null);
  };

  if (!permission) return <View style={styles.fill} />;
  if (!permission.granted) {
    return (
      <View style={[styles.fill, styles.center, { padding: 32 }]}>
        <Text style={styles.title}>Precisamos da câmera</Text>
        <Text style={styles.muted}>O app reconhece parafusos, porcas e arruelas pela câmera traseira.</Text>
        <Pressable style={styles.primaryBtn} onPress={requestPermission}>
          <Text style={styles.primaryBtnText}>Permitir câmera</Text>
        </Pressable>
      </View>
    );
  }

  const counts = Object.entries(result?.counts ?? {});
  const discarded = result?.objects.filter((o) => o.status !== 'ok').length ?? 0;
  const connected = !!result && !error;

  return (
    <View style={styles.fill} onLayout={(e) => setView(e.nativeEvent.layout)}>
      <CameraView
        ref={camera}
        style={StyleSheet.absoluteFill}
        facing="back"
        animateShutter={false}
        pictureSize={pictureSize}
        onCameraReady={onCameraReady}
        onMountError={(e) => console.warn('Câmera:', e.message)}
      />

      {view && (
        <DetectionOverlay
          view={view}
          cover={cover}
          roiRect={roiRect}
          result={result}
          onSelect={selectObject}
          selectedId={capture?.object.id ?? null}
        />
      )}

      {/* barra superior: conexão, modelo e desempenho */}
      <View style={[styles.topBar, { paddingTop: insets.top + 8 }]}>
        <View style={styles.pill}>
          <View style={[styles.dot, { backgroundColor: connected ? '#4ade80' : error ? '#f87171' : '#a1a1aa' }]} />
          <Text style={styles.pillText} numberOfLines={1}>
            {connected
              ? `Modelo: ${result.model ?? 'nenhum'} · ${fps.toFixed(1)} fps · ${Math.round(latency)} ms`
              : error
                ? 'Sem conexão'
                : 'Conectando…'}
          </Text>
        </View>
        <Pressable onPress={() => setSettingsOpen(true)} style={styles.gear} hitSlop={10}>
          <Text style={styles.gearText}>⚙︎</Text>
        </Pressable>
      </View>
      {connected && (
        <Text style={[styles.timing, { top: insets.top + 56 }]} numberOfLines={1}>
          foto {Math.round(timing.capture)} · leitura {Math.round(timing.read)} · rede {Math.round(timing.network)} ·
          servidor {Math.round(timing.server)} ms
        </Text>
      )}

      {/* painel inferior: contagem por classe */}
      <View style={[styles.bottom, { paddingBottom: insets.bottom + 14 }]}>
        {error ? (
          <Text style={styles.error}>{error}. Toque em ⚙︎ para conferir o endereço.</Text>
        ) : result && !result.model ? (
          <Text style={styles.warn}>Nenhum modelo ativo: treine um na aba Treino da web.</Text>
        ) : null}
        {counts.length > 0 ? (
          <View style={styles.chips}>
            {counts.map(([key, n]) => (
              <View key={key} style={[styles.chip, key === 'nao_identificado' && styles.chipMuted]}>
                <Text style={styles.chipCount}>{n}</Text>
                <Text style={styles.chipLabel}>{labelOf(key)}</Text>
              </View>
            ))}
          </View>
        ) : (
          <Text style={styles.hint}>
            {result
              ? discarded
                ? 'Peça cortada ou pequena demais: centralize no quadro'
                : 'Coloque as peças dentro do quadro amarelo'
              : 'Aponte a câmera para as peças'}
          </Text>
        )}
        {counts.length > 0 && (
          <Text style={styles.tip}>Toque numa peça para salvar no dataset</Text>
        )}
      </View>

      {url && <CaptureSheet apiUrl={url} capture={capture} onClose={closeCapture} />}
      {url && <SettingsSheet visible={settingsOpen} url={url} onClose={() => setSettingsOpen(false)} onSave={setUrl} />}
    </View>
  );
}

const styles = StyleSheet.create({
  fill: { flex: 1, backgroundColor: '#09090b' },
  center: { alignItems: 'center', justifyContent: 'center', gap: 14 },
  title: { color: '#fafafa', fontSize: 20, fontWeight: '700' },
  muted: { color: '#a1a1aa', textAlign: 'center' },
  primaryBtn: { backgroundColor: '#facc15', borderRadius: 10, paddingHorizontal: 20, paddingVertical: 12 },
  primaryBtnText: { color: '#09090b', fontWeight: '700' },
  topBar: { position: 'absolute', left: 0, right: 0, top: 0, flexDirection: 'row', alignItems: 'center', gap: 10, paddingHorizontal: 14 },
  pill: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
    backgroundColor: 'rgba(9,9,11,0.7)',
    borderRadius: 999,
    paddingHorizontal: 12,
    paddingVertical: 8,
  },
  dot: { width: 8, height: 8, borderRadius: 4 },
  pillText: { color: '#e4e4e7', fontSize: 13, flexShrink: 1 },
  timing: { position: 'absolute', left: 26, right: 26, color: '#a1a1aa', fontSize: 11 },
  gear: { width: 38, height: 38, borderRadius: 19, backgroundColor: 'rgba(9,9,11,0.7)', alignItems: 'center', justifyContent: 'center' },
  gearText: { color: '#fafafa', fontSize: 18 },
  bottom: { position: 'absolute', left: 0, right: 0, bottom: 0, paddingHorizontal: 14, paddingTop: 14, gap: 10, backgroundColor: 'rgba(9,9,11,0.72)' },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  chip: { flexDirection: 'row', alignItems: 'center', gap: 6, backgroundColor: '#16a34a', borderRadius: 10, paddingHorizontal: 12, paddingVertical: 8 },
  chipMuted: { backgroundColor: '#b45309' },
  chipCount: { color: '#fff', fontSize: 18, fontWeight: '800' },
  chipLabel: { color: '#fff', fontSize: 15, fontWeight: '600' },
  tip: { color: '#a1a1aa', fontSize: 12, textAlign: 'center' },
  hint: { color: '#d4d4d8', fontSize: 15, textAlign: 'center', paddingVertical: 8 },
  error: { color: '#fca5a5', fontSize: 13 },
  warn: { color: '#fcd34d', fontSize: 13 },
});
