export interface DocPediaRuntimeConfig {
  apiUrl: string;
  cognitoUserPoolId: string;
  cognitoClientId: string;
  awsRegion: string;
  environment: string;
  patientContextEnabled: boolean;
}

const DEFAULT_API_BASE_URL = "http://localhost:8000";
const DEFAULT_AWS_REGION = "ap-south-1";

export function normalizeBaseUrl(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

export function isLocalhostOrigin(): boolean {
  if (typeof window === "undefined") {
    return false;
  }
  const host = window.location.hostname.toLowerCase();
  return (
    host === "localhost" ||
    host === "127.0.0.1" ||
    host === "::1" ||
    host === "[::1]"
  );
}

function isLocalhostApiUrl(url: string): boolean {
  const lower = url.trim().toLowerCase();
  return (
    lower.startsWith("http://localhost") ||
    lower.startsWith("http://127.0.0.1") ||
    lower.startsWith("http://[::1]")
  );
}

interface RawConfigJson {
  apiUrl?: unknown;
  cognitoUserPoolId?: unknown;
  cognitoClientId?: unknown;
  awsRegion?: unknown;
  region?: unknown;
  environment?: unknown;
  patientContextEnabled?: unknown;
}

export async function loadRuntimeConfig(): Promise<DocPediaRuntimeConfig> {
  const envApiUrl = process.env.NEXT_PUBLIC_API_URL?.trim() ?? "";
  const envPoolId = process.env.NEXT_PUBLIC_COGNITO_USER_POOL_ID?.trim() ?? "";
  const envClientId = process.env.NEXT_PUBLIC_COGNITO_CLIENT_ID?.trim() ?? "";
  const envRegion = process.env.NEXT_PUBLIC_AWS_REGION?.trim() ?? "";

  let jsonConfig: RawConfigJson | null = null;
  try {
    const response = await fetch("/config.json", {
      method: "GET",
      headers: { Accept: "application/json" },
      cache: "no-store",
    });
    if (response.ok) {
      jsonConfig = (await response.json()) as RawConfigJson;
    }
  } catch {
    // /config.json is optional locally; fall back below.
  }

  const runtimeApiUrl =
    typeof jsonConfig?.apiUrl === "string" ? jsonConfig.apiUrl.trim() : "";
  const localOrigin = isLocalhostOrigin();

  let resolvedApiUrl = runtimeApiUrl;
  if (!resolvedApiUrl && envApiUrl && (!isLocalhostApiUrl(envApiUrl) || localOrigin)) {
    resolvedApiUrl = envApiUrl;
  }
  if (!resolvedApiUrl && localOrigin) {
    resolvedApiUrl = DEFAULT_API_BASE_URL;
  }

  const cognitoUserPoolId =
    (typeof jsonConfig?.cognitoUserPoolId === "string"
      ? jsonConfig.cognitoUserPoolId.trim()
      : "") || envPoolId;

  const cognitoClientId =
    (typeof jsonConfig?.cognitoClientId === "string"
      ? jsonConfig.cognitoClientId.trim()
      : "") || envClientId;

  const awsRegion =
    (typeof jsonConfig?.awsRegion === "string"
      ? jsonConfig.awsRegion.trim()
      : typeof jsonConfig?.region === "string"
        ? jsonConfig.region.trim()
        : "") ||
    envRegion ||
    DEFAULT_AWS_REGION;

  const environment =
    (typeof jsonConfig?.environment === "string"
      ? jsonConfig.environment.trim()
      : "") || (localOrigin ? "local" : "chat-dev");

  const patientContextEnabled = jsonConfig?.patientContextEnabled === true;

  return {
    apiUrl: resolvedApiUrl ? normalizeBaseUrl(resolvedApiUrl) : "",
    cognitoUserPoolId,
    cognitoClientId,
    awsRegion,
    environment,
    patientContextEnabled,
  };
}
