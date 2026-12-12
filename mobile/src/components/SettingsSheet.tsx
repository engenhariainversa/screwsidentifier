import { useState } from 'react';
import { ActivityIndicator, KeyboardAvoidingView, Modal, Platform, Pressable, StyleSheet, Text, TextInput, View } from 'react-native';

import { type ServerInfo, defaultApiUrl, fetchServerInfo } from '../api';

type Props = {
  visible: boolean;
  url: string;
  onClose: () => void;
  onSave: (url: string | null) => void;
};

type Check = { state: 'idle' | 'loading' } | { state: 'ok'; info: ServerInfo } | { state: 'error'; message: string };

export function SettingsSheet({ visible, url, onClose, onSave }: Props) {
  const [draft, setDraft] = useState(url);
  const [check, setCheck] = useState<Check>({ state: 'idle' });

  const test = async (target: string) => {
    setCheck({ state: 'loading' });
    try {
      setCheck({ state: 'ok', info: await fetchServerInfo(target.replace(/\/$/, '')) });
    } catch (e) {
      setCheck({ state: 'error', message: e instanceof Error ? e.message : String(e) });
    }
  };

  return (
    <Modal visible={visible} animationType="slide" transparent onRequestClose={onClose} onShow={() => setDraft(url)}>
      <KeyboardAvoidingView behavior={Platform.OS === 'ios' ? 'padding' : undefined} style={styles.backdrop}>
        <View style={styles.sheet}>
          <Text style={styles.title}>Servidor</Text>
          <Text style={styles.help}>
            Endereço do backend na rede local. Rode <Text style={styles.code}>make lan</Text> no computador e use o mesmo
            Wi-Fi no celular.
          </Text>

          <TextInput
            value={draft}
            onChangeText={setDraft}
            autoCapitalize="none"
            autoCorrect={false}
            keyboardType="url"
            placeholder={defaultApiUrl()}
            placeholderTextColor="#71717a"
            style={styles.input}
          />

          <View style={styles.row}>
            <Button label="Testar" onPress={() => test(draft)} />
            <Button label="Padrão" onPress={() => setDraft(defaultApiUrl())} />
          </View>

          <View style={styles.checkBox}>
            {check.state === 'loading' && <ActivityIndicator color="#a1a1aa" />}
            {check.state === 'ok' && (
              <Text style={styles.ok}>
                Conectado · modelo ativo: {check.info.active ?? 'nenhum (treine na web)'}
              </Text>
            )}
            {check.state === 'error' && <Text style={styles.err}>Falhou: {check.message}</Text>}
          </View>

          <View style={styles.row}>
            <Button label="Cancelar" onPress={onClose} />
            <Button
              label="Salvar"
              primary
              onPress={() => {
                onSave(draft.trim() === defaultApiUrl() ? null : draft);
                onClose();
              }}
            />
          </View>
        </View>
      </KeyboardAvoidingView>
    </Modal>
  );
}

function Button({ label, onPress, primary }: { label: string; onPress: () => void; primary?: boolean }) {
  return (
    <Pressable onPress={onPress} style={({ pressed }) => [styles.btn, primary && styles.btnPrimary, pressed && { opacity: 0.7 }]}>
      <Text style={[styles.btnText, primary && styles.btnTextPrimary]}>{label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  backdrop: { flex: 1, justifyContent: 'flex-end', backgroundColor: 'rgba(0,0,0,0.5)' },
  sheet: { backgroundColor: '#18181b', padding: 20, paddingBottom: 36, borderTopLeftRadius: 18, borderTopRightRadius: 18, gap: 12 },
  title: { color: '#fafafa', fontSize: 18, fontWeight: '700' },
  help: { color: '#a1a1aa', fontSize: 13, lineHeight: 18 },
  code: { fontFamily: Platform.select({ ios: 'Menlo', default: 'monospace' }), color: '#fafafa' },
  input: {
    borderWidth: 1,
    borderColor: '#3f3f46',
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 10,
    color: '#fafafa',
    fontSize: 15,
  },
  row: { flexDirection: 'row', gap: 10 },
  checkBox: { minHeight: 22, justifyContent: 'center' },
  ok: { color: '#4ade80', fontSize: 13 },
  err: { color: '#f87171', fontSize: 13 },
  btn: { flex: 1, borderRadius: 10, paddingVertical: 11, alignItems: 'center', backgroundColor: '#27272a' },
  btnPrimary: { backgroundColor: '#facc15' },
  btnText: { color: '#fafafa', fontWeight: '600' },
  btnTextPrimary: { color: '#09090b' },
});
