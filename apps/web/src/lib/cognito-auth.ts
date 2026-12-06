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
    if (Date.now() >= parsed.expiresAtMs) {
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
