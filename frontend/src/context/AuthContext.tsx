import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import { apiClient, configureApiAuth } from "../api/client";
import type { UserProfile } from "../types/api";

interface AuthContextValue {
  user: UserProfile | null;
  token: string | null;
  loading: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | undefined>(undefined);
const TOKEN_STORAGE_KEY = "securebank_access_token";

export function AuthProvider({ children }: { children: React.ReactNode }) {
  const [token, setToken] = useState<string | null>(() => {
    try {
      return window.sessionStorage.getItem(TOKEN_STORAGE_KEY);
    } catch {
      return null;
    }
  });
  const [user, setUser] = useState<UserProfile | null>(null);
  const [loading, setLoading] = useState<boolean>(Boolean(token));

  const clearAuth = useCallback(() => {
    setToken(null);
    setUser(null);
    try {
      window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
  }, []);

  useEffect(() => {
    configureApiAuth(() => token, clearAuth);
  }, [token, clearAuth]);

  useEffect(() => {
    let active = true;
    if (!token) {
      setLoading(false);
      return;
    }
    setLoading(true);
    apiClient
      .getMe()
      .then((profile) => {
        if (active) setUser(profile);
      })
      .catch(() => {
        if (active) clearAuth();
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [token, clearAuth]);

  const login = useCallback(async (email: string, password: string) => {
    const res = await apiClient.login(email, password);
    try {
      window.sessionStorage.setItem(TOKEN_STORAGE_KEY, res.access_token);
    } catch {
      // Ignore storage errors
    }
    setToken(res.access_token);
    configureApiAuth(() => res.access_token, clearAuth);
    const profile = await apiClient.getMe();
    setUser(profile);
  }, [clearAuth]);

  const register = useCallback(async (email: string, password: string) => {
    await apiClient.register(email, password);
  }, []);

  const logout = useCallback(async () => {
    try {
      if (token) {
        await apiClient.logout();
      }
    } catch {
      // Always clear client state even if token already expired
    } finally {
      clearAuth();
    }
  }, [token, clearAuth]);

  return (
    <AuthContext.Provider value={{ user, token, loading, login, register, logout }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
