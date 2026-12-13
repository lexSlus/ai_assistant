import { load } from '@tauri-apps/plugin-store';

declare global {
    interface Window {
        __TAURI_INTERNALS__?: unknown;
    }
}

const DEFAULT_SERVER = import.meta.env.VITE_API_URL?.replace(/\/$/, '') ?? 'http://localhost:8002';

let _serverUrl: string | null = null;

const isTauri = () => typeof window !== 'undefined' && !!window.__TAURI_INTERNALS__;

export async function getServerUrl(): Promise<string> {
    if (_serverUrl) return _serverUrl;

    if (isTauri()) {
        try {
            const store = await load('config.json', { defaults: { serverUrl: DEFAULT_SERVER } });
            const saved = await store.get<string>('serverUrl');
            _serverUrl = saved ?? DEFAULT_SERVER;
        } catch {
            _serverUrl = DEFAULT_SERVER;
        }
    } else {
        _serverUrl = DEFAULT_SERVER;
    }

    return _serverUrl!;
}

export async function setServerUrl(url: string): Promise<void> {
    _serverUrl = url.replace(/\/$/, '');
    if (isTauri()) {
        const store = await load('config.json', { defaults: { serverUrl: DEFAULT_SERVER } });
        await store.set('serverUrl', _serverUrl);
        await store.save();
    }
}

export async function getApiBase(): Promise<string> {
    return `${await getServerUrl()}/api/v1`;
}

export const CHAT_URL = `${DEFAULT_SERVER}/api/v1/chat`;
