import AsyncStorage from '@react-native-async-storage/async-storage';
import { useCallback, useEffect, useState } from 'react';

import { defaultApiUrl } from './api';

const KEY = 'screws.apiUrl';

/** URL do backend: a salva pelo usuário ou, sem ela, o IP de quem roda o `expo start`. */
export function useServerUrl() {
  const [url, setUrlState] = useState<string | null>(null);

  useEffect(() => {
    AsyncStorage.getItem(KEY)
      .then((saved) => setUrlState(saved || defaultApiUrl()))
      .catch(() => setUrlState(defaultApiUrl()));
  }, []);

  const setUrl = useCallback((next: string | null) => {
    const clean = next?.trim().replace(/\/$/, '');
    if (clean) {
      const withScheme = /^https?:\/\//.test(clean) ? clean : `http://${clean}`;
      setUrlState(withScheme);
      AsyncStorage.setItem(KEY, withScheme).catch(() => {});
    } else {
      setUrlState(defaultApiUrl());
      AsyncStorage.removeItem(KEY).catch(() => {});
    }
  }, []);

  return { url, setUrl };
}
