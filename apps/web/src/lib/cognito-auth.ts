import {
  AssociateSoftwareTokenCommand,
  ChallengeNameType,
  CognitoIdentityProviderClient,
  ConfirmSignUpCommand,
  GlobalSignOutCommand,
  InitiateAuthCommand,
  ResendConfirmationCodeCommand,
  RespondToAuthChallengeCommand,
  SignUpCommand,
  VerifySoftwareTokenCommand,
} from "@aws-sdk/client-cognito-identity-provider";

export class AuthRefreshUnavailableError extends Error {
  constructor(message = "Session refresh temporarily unavailable") {
    super(message);
    this.name = "AuthRefreshUnavailableError";
  }
}

export interface AuthTokens {
  idToken: string;
  accessToken: string;
  refreshToken?: string;
  expiresAtMs: number;
}

export type SignInStepResult =
  | { kind: "AUTHENTICATED"; tokens: AuthTokens }
  | {
      kind: "MFA_SETUP";
      session: string;
      secretCode: string;
      otpauthUri: string;
      email: string;
    }
  | {
      kind: "SOFTWARE_TOKEN_MFA";
      session: string;
      email: string;
    }
  | {
      kind: "NEW_PASSWORD_REQUIRED";
      session: string;
      email: string;
    };

export interface CognitoAuthConfig {
  region: string;
  clientId: string;
}

export const IDLE_WARNING_MS = 13 * 60 * 1000;
export const IDLE_TIMEOUT_MS = 15 * 60 * 1000;
export const TOKEN_REFRESH_THRESHOLD_MS = 2 * 60 * 1000;

export interface CognitoSessionContext {
  cognitoConfig: CognitoAuthConfig | null;
  tokens: AuthTokens | null;
  onTokensRefreshed?: (nextTokens: AuthTokens) => void;
  onSessionExpired?: () => void;
  onVerificationInactive?: () => Promise<void> | void;
}

const SESSION_STORAGE_KEY = "docpedia_auth_session_v1";

function createClient(region: string): CognitoIdentityProviderClient {
  return new CognitoIdentityProviderClient({ region });
}

export function buildOtpAuthUri(
  email: string,
  secretCode: string,
  issuer = "DocPedia"
): string {
  const label = encodeURIComponent(`${issuer}:${email}`);
  const encodedIssuer = encodeURIComponent(issuer);
  const encodedSecret = encodeURIComponent(secretCode);
  return `otpauth://totp/${label}?secret=${encodedSecret}&issuer=${encodedIssuer}`;
}

export function loadStoredSession(): AuthTokens | null {
  if (typeof window === "undefined") {
    return null;
  }
  try {
    const raw = window.sessionStorage.getItem(SESSION_STORAGE_KEY);
    if (!raw) {
      return null;
    }
    const parsed = JSON.parse(raw) as AuthTokens;
    if (!parsed.idToken || !parsed.accessToken || !parsed.expiresAtMs) {
      return null;
    }
    if (Date.now() >= parsed.expiresAtMs && !parsed.refreshToken) {
      window.sessionStorage.removeItem(SESSION_STORAGE_KEY);
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export function saveStoredSession(tokens: AuthTokens | null): void {
  if (typeof window === "undefined") {
    return;
  }
  if (!tokens) {
    window.sessionStorage.removeItem(SESSION_STORAGE_KEY);
    return;
  }
  window.sessionStorage.setItem(SESSION_STORAGE_KEY, JSON.stringify(tokens));
}

function toAuthTokens(result: {
  IdToken?: string;
  AccessToken?: string;
  RefreshToken?: string;
  ExpiresIn?: number;
}): AuthTokens {
  if (!result.IdToken || !result.AccessToken) {
    throw new Error("Cognito did not return ID and Access tokens");
  }
  const expiresInSeconds = result.ExpiresIn ?? 900;
  return {
    idToken: result.IdToken,
    accessToken: result.AccessToken,
    refreshToken: result.RefreshToken,
    expiresAtMs: Date.now() + expiresInSeconds * 1000,
  };
}

export async function signUpDoctor(
  cfg: CognitoAuthConfig,
  params: { email: string; password: string; fullName: string }
): Promise<{ userConfirmed: boolean }> {
  const client = createClient(cfg.region);
  const res = await client.send(
    new SignUpCommand({
      ClientId: cfg.clientId,
      Username: params.email.trim(),
      Password: params.password,
      UserAttributes: [
        { Name: "email", Value: params.email.trim() },
        { Name: "name", Value: params.fullName.trim() },
      ],
    })
  );
  return { userConfirmed: Boolean(res.UserConfirmed) };
}

export async function confirmDoctorSignUp(
  cfg: CognitoAuthConfig,
  params: { email: string; code: string }
): Promise<void> {
  const client = createClient(cfg.region);
  await client.send(
    new ConfirmSignUpCommand({
      ClientId: cfg.clientId,
      Username: params.email.trim(),
      ConfirmationCode: params.code.trim(),
    })
  );
}

export async function resendDoctorConfirmationCode(
  cfg: CognitoAuthConfig,
  email: string
): Promise<void> {
  const client = createClient(cfg.region);
  await client.send(
    new ResendConfirmationCodeCommand({
      ClientId: cfg.clientId,
      Username: email.trim(),
    })
  );
}

export async function signInDoctor(
  cfg: CognitoAuthConfig,
  params: { email: string; password: string }
): Promise<SignInStepResult> {
  const client = createClient(cfg.region);
  const email = params.email.trim();
  const res = await client.send(
    new InitiateAuthCommand({
      AuthFlow: "USER_PASSWORD_AUTH",
      ClientId: cfg.clientId,
      AuthParameters: {
        USERNAME: email,
        PASSWORD: params.password,
      },
    })
  );

  if (res.AuthenticationResult) {
    return {
      kind: "AUTHENTICATED",
      tokens: toAuthTokens(res.AuthenticationResult),
    };
  }

  const session = res.Session;
  if (!session) {
    throw new Error("Cognito did not return an auth session or tokens");
  }

  if (res.ChallengeName === ChallengeNameType.MFA_SETUP) {
    const assoc = await client.send(
      new AssociateSoftwareTokenCommand({ Session: session })
    );
    if (!assoc.SecretCode || !assoc.Session) {
      throw new Error("Failed to initialize TOTP authenticator setup");
    }
    return {
      kind: "MFA_SETUP",
      session: assoc.Session,
      secretCode: assoc.SecretCode,
      otpauthUri: buildOtpAuthUri(email, assoc.SecretCode),
      email,
    };
  }

  if (res.ChallengeName === ChallengeNameType.SOFTWARE_TOKEN_MFA) {
    return {
      kind: "SOFTWARE_TOKEN_MFA",
      session,
      email,
    };
  }

  if (res.ChallengeName === ChallengeNameType.NEW_PASSWORD_REQUIRED) {
    return {
      kind: "NEW_PASSWORD_REQUIRED",
      session,
      email,
    };
  }

  throw new Error(
    `Unsupported authentication challenge: ${res.ChallengeName ?? "unknown"}`
  );
}

export async function completeTotpMfaSetup(
  cfg: CognitoAuthConfig,
  params: { email: string; session: string; totpCode: string }
): Promise<AuthTokens> {
  const client = createClient(cfg.region);
  const verify = await client.send(
    new VerifySoftwareTokenCommand({
      Session: params.session,
      UserCode: params.totpCode.trim(),
      FriendlyDeviceName: "DocPedia Authenticator",
    })
  );

  if (verify.Status !== "SUCCESS") {
    throw new Error("Authenticator verification failed");
  }

  const nextSession = verify.Session ?? params.session;
  const challenge = await client.send(
    new RespondToAuthChallengeCommand({
      ClientId: cfg.clientId,
      ChallengeName: ChallengeNameType.MFA_SETUP,
      Session: nextSession,
      ChallengeResponses: {
        USERNAME: params.email.trim(),
      },
    })
  );

  if (!challenge.AuthenticationResult) {
    throw new Error("MFA setup did not complete authentication");
  }
  return toAuthTokens(challenge.AuthenticationResult);
}

export async function completeTotpMfaChallenge(
  cfg: CognitoAuthConfig,
  params: { email: string; session: string; totpCode: string }
): Promise<AuthTokens> {
  const client = createClient(cfg.region);
  const challenge = await client.send(
    new RespondToAuthChallengeCommand({
      ClientId: cfg.clientId,
      ChallengeName: ChallengeNameType.SOFTWARE_TOKEN_MFA,
      Session: params.session,
      ChallengeResponses: {
        USERNAME: params.email.trim(),
        SOFTWARE_TOKEN_MFA_CODE: params.totpCode.trim(),
      },
    })
  );

  if (!challenge.AuthenticationResult) {
    throw new Error("Invalid authenticator code");
  }
  return toAuthTokens(challenge.AuthenticationResult);
}

export async function completeNewPasswordChallenge(
  cfg: CognitoAuthConfig,
  params: { email: string; session: string; newPassword: string }
): Promise<SignInStepResult> {
  const client = createClient(cfg.region);
  const email = params.email.trim();
  const challenge = await client.send(
    new RespondToAuthChallengeCommand({
      ClientId: cfg.clientId,
      ChallengeName: ChallengeNameType.NEW_PASSWORD_REQUIRED,
      Session: params.session,
      ChallengeResponses: {
        USERNAME: email,
        NEW_PASSWORD: params.newPassword,
      },
    })
  );

  if (challenge.AuthenticationResult) {
    return {
      kind: "AUTHENTICATED",
      tokens: toAuthTokens(challenge.AuthenticationResult),
    };
  }

  if (
    challenge.ChallengeName === ChallengeNameType.MFA_SETUP &&
    challenge.Session
  ) {
    const assoc = await client.send(
      new AssociateSoftwareTokenCommand({ Session: challenge.Session })
    );
    if (!assoc.SecretCode || !assoc.Session) {
      throw new Error("Failed to initialize TOTP authenticator setup");
    }
    return {
      kind: "MFA_SETUP",
      session: assoc.Session,
      secretCode: assoc.SecretCode,
      otpauthUri: buildOtpAuthUri(email, assoc.SecretCode),
      email,
    };
  }

  throw new Error("Password update requires an unsupported follow-up challenge");
}

export async function signOutDoctor(
  cfg: CognitoAuthConfig | null,
  accessToken?: string
): Promise<void> {
  saveStoredSession(null);
  if (cfg && accessToken) {
    try {
      const client = createClient(cfg.region);
      await client.send(new GlobalSignOutCommand({ AccessToken: accessToken }));
    } catch {
      // Local session is already cleared; ignore network sign-out errors.
    }
  }
}

let inFlightRefresh: Promise<AuthTokens> | null = null;

export async function refreshDoctorSession(
  cfg: CognitoAuthConfig,
  tokens: AuthTokens
): Promise<AuthTokens> {
  if (!tokens.refreshToken) {
    throw new Error("No Cognito refresh token available");
  }
  if (inFlightRefresh) {
    return inFlightRefresh;
  }

  inFlightRefresh = (async () => {
    const client = createClient(cfg.region);
    const res = await client.send(
      new InitiateAuthCommand({
        AuthFlow: "REFRESH_TOKEN_AUTH",
        ClientId: cfg.clientId,
        AuthParameters: {
          REFRESH_TOKEN: tokens.refreshToken!,
        },
      })
    );
    if (!res.AuthenticationResult) {
      throw new Error("Cognito refresh did not return AuthenticationResult");
    }
    const nextTokens = toAuthTokens({
      ...res.AuthenticationResult,
      RefreshToken: res.AuthenticationResult.RefreshToken ?? tokens.refreshToken,
    });
    saveStoredSession(nextTokens);
    return nextTokens;
  })();

  try {
    return await inFlightRefresh;
  } finally {
    inFlightRefresh = null;
  }
}

export async function ensureFreshTokens(
  ctx: CognitoSessionContext,
  forceRefresh = false
): Promise<AuthTokens | null> {
  if (!ctx.tokens) {
    return null;
  }
  const msRemaining = ctx.tokens.expiresAtMs - Date.now();
  const shouldRefresh = forceRefresh || msRemaining <= TOKEN_REFRESH_THRESHOLD_MS;

  if (shouldRefresh && ctx.cognitoConfig && ctx.tokens.refreshToken) {
    const refreshed = await refreshDoctorSession(ctx.cognitoConfig, ctx.tokens);
    ctx.onTokensRefreshed?.(refreshed);
    return refreshed;
  }
  return ctx.tokens;
}

export interface AuthorizedFetchOptions {
  tokenHeader?: string;
  includeContentSha256?: boolean;
}

async function computeSha256Hex(payload: Uint8Array): Promise<string> {
  const copy = new Uint8Array(payload.byteLength);
  copy.set(payload);
  const digest = await crypto.subtle.digest("SHA-256", copy.buffer);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

export async function authorizedFetch(
  url: string,
  init: RequestInit,
  auth: string | CognitoSessionContext,
  options?: AuthorizedFetchOptions
): Promise<Response> {
  const headerName = options?.tokenHeader?.trim() || "Authorization";
  const isCustomHeader = headerName.toLowerCase() !== "authorization";

  let preparedBody: BodyInit | null | undefined = init.body;
  let payloadSha256Hex: string | null = null;
  if (options?.includeContentSha256 && typeof init.body === "string") {
    const bodyBytes = new TextEncoder().encode(init.body);
    preparedBody = bodyBytes;
    payloadSha256Hex = await computeSha256Hex(bodyBytes);
  }

  const buildHeaders = (idToken: string): Headers => {
    const headers = new Headers(init.headers);
    if ((typeof init.body === "string" || preparedBody instanceof Uint8Array) && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }
    if (isCustomHeader) {
      headers.delete("Authorization");
      headers.set(headerName, idToken);
    } else {
      headers.set("Authorization", `Bearer ${idToken}`);
    }
    if (payloadSha256Hex) {
      headers.set("x-amz-content-sha256", payloadSha256Hex);
    }
    return headers;
  };

  if (typeof auth === "string") {
    return fetch(url, { ...init, body: preparedBody, headers: buildHeaders(auth) });
  }

  let activeTokens: AuthTokens | null;
  try {
    activeTokens = await ensureFreshTokens(auth);
  } catch (err) {
    if (err instanceof Error && err.name === "NotAuthorizedException") {
      saveStoredSession(null);
      auth.onSessionExpired?.();
      throw err;
    }
    throw new AuthRefreshUnavailableError();
  }
  if (!activeTokens) {
    throw new Error("No authenticated session available");
  }

  const res = await fetch(url, {
    ...init,
    body: preparedBody,
    headers: buildHeaders(activeTokens.idToken),
  });

  const shouldRefreshForGroup =
    res.status === 403 &&
    Boolean(auth.cognitoConfig && activeTokens.refreshToken) &&
    (await res
      .clone()
      .json()
      .then((b: { error?: unknown } | null) => b?.error === "group_missing")
      .catch(() => false));

  if ((res.status === 401 || shouldRefreshForGroup) && auth.cognitoConfig && activeTokens.refreshToken) {
    try {
      const refreshed = await ensureFreshTokens(
        { ...auth, tokens: activeTokens },
        true
      );
      if (refreshed) {
        const retried = await fetch(url, {
          ...init,
          body: preparedBody,
          headers: buildHeaders(refreshed.idToken),
        });
        if (retried.status === 401) {
          saveStoredSession(null);
          auth.onSessionExpired?.();
        }
        return retried;
      }
    } catch (err) {
      if (err instanceof Error && err.name === "NotAuthorizedException") {
        if (res.status === 401 || shouldRefreshForGroup) {
          saveStoredSession(null);
          auth.onSessionExpired?.();
        }
        throw err;
      }
      if (res.status === 401) {
        throw new AuthRefreshUnavailableError();
      }
      return res;
    }
  }

  if (res.status === 401) {
    saveStoredSession(null);
    auth.onSessionExpired?.();
  }

  return res;
}
