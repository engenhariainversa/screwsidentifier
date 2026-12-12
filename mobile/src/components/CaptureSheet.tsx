import { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  KeyboardAvoidingView,
  Modal,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';

import { type DetectedObject, type Roi, captureSample, fetchDataset, labelOf } from '../api';

export type Capture = {
  frameUri: string;
  /** Orientação EXIF da foto (a foto sai do sensor sem girar). */
  orientation: number;
  imageSize: [number, number];
  roi: Roi;
  object: DetectedObject;
};

type Props = {
  apiUrl: string;
  capture: Capture | null;
  onClose: () => void;
};

const PREVIEW = 200;

/**
 * Tela para ensinar o modelo: mostra o recorte da peça tocada, deixa escolher a categoria
 * e manda a foto do frame para o backend salvar o recorte no dataset.
 */
export function CaptureSheet({ apiUrl, capture, onClose }: Props) {
  const [classes, setClasses] = useState<string[] | null>(null);
  const [counts, setCounts] = useState<Record<string, number>>({});
  const [label, setLabel] = useState<string | null>(null);
  const [newLabel, setNewLabel] = useState('');
  const [sending, setSending] = useState(false);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);

  // Ao abrir: recarrega as classes e começa sem categoria (a escolha é sempre de quem toca).
  const [openedFor, setOpenedFor] = useState<Capture | null>(null);
  if (capture !== openedFor) {
    setOpenedFor(capture);
    setLabel(null);
    setNewLabel('');
    setMessage(null);
    setClasses(null);
  }

  useEffect(() => {
    if (!capture) return;
    let alive = true;
    fetchDataset(apiUrl)
      .then((d) => {
        if (!alive) return;
        setClasses(d.classes);
        setCounts(d.counts);
      })
      .catch(() => alive && setClasses([]));
    return () => {
      alive = false;
    };
  }, [apiUrl, capture]);

  const chosen = newLabel.trim() || label;

  const send = async () => {
    if (!capture || !chosen) return;
    setSending(true);
    setMessage(null);
    try {
      const res = await captureSample(apiUrl, capture.frameUri, capture.roi, capture.object, chosen);
      setMessage({ ok: true, text: `Salvo em ${labelOf(res.label)} (${res.counts[res.label]} imagens). Treine de novo na web para aplicar.` });
      setTimeout(onClose, 1400);
    } catch (e) {
      setMessage({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setSending(false);
    }
  };

  return (
    <Modal visible={!!capture} transparent animationType="slide" onRequestClose={onClose}>
      <KeyboardAvoidingView style={styles.backdrop} behavior={Platform.OS === 'ios' ? 'padding' : undefined}>
        <Pressable style={StyleSheet.absoluteFill} onPress={onClose} />
        <View style={styles.sheet}>
          <Text style={styles.title}>Salvar peça no dataset</Text>
          {capture && <Crop capture={capture} />}
          {capture?.object.label && (
            <Text style={styles.muted}>
              O modelo disse: {capture.object.text.trim()}
              {capture.object.accepted ? '' : ' (recusado)'}
            </Text>
          )}

          <Text style={styles.section}>Categoria</Text>
          {classes === null ? (
            <ActivityIndicator color="#facc15" />
          ) : (
            <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.chips}>
              {classes.map((c) => {
                const active = !newLabel.trim() && label === c;
                return (
                  <Pressable
                    key={c}
                    onPress={() => {
                      setLabel(c);
                      setNewLabel('');
                    }}
                    style={[styles.chip, active && styles.chipActive]}
                  >
                    <Text style={[styles.chipText, active && styles.chipTextActive]}>
                      {labelOf(c)} <Text style={styles.chipCount}>{counts[c] ?? 0}</Text>
                    </Text>
                  </Pressable>
                );
              })}
            </ScrollView>
          )}
          <TextInput
            value={newLabel}
            onChangeText={setNewLabel}
            placeholder="ou digite uma categoria nova"
            placeholderTextColor="#71717a"
            autoCapitalize="none"
            autoCorrect={false}
            style={styles.input}
          />

          {message && <Text style={message.ok ? styles.ok : styles.error}>{message.text}</Text>}

          <View style={styles.row}>
            <Pressable style={[styles.btn, styles.btnGhost]} onPress={onClose}>
              <Text style={styles.btnGhostText}>Cancelar</Text>
            </Pressable>
            <Pressable
              style={[styles.btn, styles.btnPrimary, (!chosen || sending || message?.ok) && styles.btnDisabled]}
              disabled={!chosen || sending || !!message?.ok}
              onPress={send}
            >
              <Text style={styles.btnPrimaryText}>
                {sending ? 'Enviando…' : chosen ? `Enviar como ${labelOf(chosen)}` : 'Escolha a categoria'}
              </Text>
            </Pressable>
          </View>
        </View>
      </KeyboardAvoidingView>
    </Modal>
  );
}

/**
 * Recorte da peça na foto do frame, com a mesma folga que o backend usa (15% do maior lado).
 *
 * A foto sai do sensor sem girar (`skipProcessing`); o backend aplica o EXIF, e a bbox vem
 * nas coordenadas da foto já em pé. Se o `Image` não aplicar o EXIF (a proporção que ele
 * informa não bate com a do backend), giramos a imagem aqui.
 */
function Crop({ capture }: { capture: Capture }) {
  const [natural, setNatural] = useState<{ uri: string; w: number; h: number } | null>(null);
  useEffect(() => {
    Image.getSize(capture.frameUri, (w, h) => setNatural({ uri: capture.frameUri, w, h }), () => {});
  }, [capture.frameUri]);

  const [W, H] = capture.imageSize;
  const [bx, by, bw, bh] = capture.object.bbox;
  const pad = Math.max(12, 0.15 * Math.max(bw * W, bh * H));
  const x0 = Math.max(bx * W - pad, 0);
  const y0 = Math.max(by * H - pad, 0);
  const x1 = Math.min((bx + bw) * W + pad, W);
  const y1 = Math.min((by + bh) * H + pad, H);
  const s = PREVIEW / Math.max(x1 - x0, y1 - y0);

  // caixa da foto em pé, em px do preview
  const left = -x0 * s + (PREVIEW - (x1 - x0) * s) / 2;
  const top = -y0 * s + (PREVIEW - (y1 - y0) * s) / 2;
  const upright = { w: W * s, h: H * s };

  const known = natural?.uri === capture.frameUri ? natural : null;
  const needsTurn = !!known && known.w > known.h !== W > H;
  const angle = !needsTurn ? 0 : capture.orientation === 8 ? -90 : capture.orientation === 3 ? 180 : 90;
  // girando 90°, a imagem é desenhada com as medidas trocadas e centralizada na caixa em pé
  const drawn = angle === 90 || angle === -90 ? { w: upright.h, h: upright.w } : upright;

  return (
    <View style={styles.preview}>
      {known && (
        <Image
          source={{ uri: capture.frameUri }}
          style={{
            position: 'absolute',
            width: drawn.w,
            height: drawn.h,
            left: left + upright.w / 2 - drawn.w / 2,
            top: top + upright.h / 2 - drawn.h / 2,
            transform: angle ? [{ rotate: `${angle}deg` }] : undefined,
          }}
        />
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  backdrop: { flex: 1, justifyContent: 'flex-end', backgroundColor: 'rgba(0,0,0,0.45)' },
  sheet: {
    backgroundColor: '#18181b',
    borderTopLeftRadius: 18,
    borderTopRightRadius: 18,
    padding: 18,
    paddingBottom: 30,
    gap: 10,
  },
  title: { color: '#fafafa', fontSize: 18, fontWeight: '700' },
  muted: { color: '#a1a1aa', fontSize: 13, textAlign: 'center' },
  section: { color: '#d4d4d8', fontSize: 13, fontWeight: '600', marginTop: 4 },
  preview: {
    alignSelf: 'center',
    width: PREVIEW,
    height: PREVIEW,
    borderRadius: 12,
    overflow: 'hidden',
    backgroundColor: '#09090b',
    borderWidth: 1,
    borderColor: '#3f3f46',
  },
  chips: { gap: 8, paddingVertical: 2 },
  chip: { borderRadius: 999, borderWidth: 1, borderColor: '#3f3f46', paddingHorizontal: 14, paddingVertical: 8 },
  chipActive: { backgroundColor: '#facc15', borderColor: '#facc15' },
  chipText: { color: '#e4e4e7', fontSize: 15, fontWeight: '600' },
  chipTextActive: { color: '#09090b' },
  chipCount: { fontWeight: '400', fontSize: 13 },
  input: {
    borderWidth: 1,
    borderColor: '#3f3f46',
    borderRadius: 10,
    color: '#fafafa',
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 15,
  },
  ok: { color: '#86efac', fontSize: 13 },
  error: { color: '#fca5a5', fontSize: 13 },
  row: { flexDirection: 'row', gap: 10, marginTop: 6 },
  btn: { flex: 1, borderRadius: 10, paddingVertical: 12, alignItems: 'center' },
  btnGhost: { borderWidth: 1, borderColor: '#3f3f46', flex: 0, paddingHorizontal: 18 },
  btnGhostText: { color: '#e4e4e7', fontWeight: '600' },
  btnPrimary: { backgroundColor: '#facc15' },
  btnPrimaryText: { color: '#09090b', fontWeight: '700' },
  btnDisabled: { opacity: 0.45 },
});
