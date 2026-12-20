import { createContext, useContext, useEffect, useState, type ReactNode } from 'react';
import { en } from './en';
import { ru } from './ru';

export { en };
export type Messages = typeof en;
type Language = 'ru' | 'en';
const storageKey = 'palletscan.language';

function initialLanguage(): Language {
  try {
    return localStorage.getItem(storageKey) === 'en' ? 'en' : 'ru';
  } catch {
    return 'ru';
  }
}

const LanguageContext = createContext({
  t: ru,
  language: 'ru' as Language,
  changeLanguage: (_language: Language) => {},
});

export function LanguageProvider({ children }: { children: ReactNode }) {
  const [language, changeLanguage] = useState(initialLanguage);
  const t = language === 'ru' ? ru : en;

  useEffect(() => {
    document.documentElement.lang = language;
    document.title = t.title;
    try {
      localStorage.setItem(storageKey, language);
    } catch {
      // Storage may be disabled. The selection still works for this session.
    }
  }, [language, t]);

  return (
    <LanguageContext.Provider value={{ t, language, changeLanguage }}>
      {children}
    </LanguageContext.Provider>
  );
}

export const useT = () => useContext(LanguageContext);
