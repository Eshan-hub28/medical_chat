export interface DocPediaRuntimeConfig {
  apiUrl: string;
  cognitoUserPoolId: string;
  cognitoClientId: string;
  awsRegion: string;
  environment: string;
}

const DEFAULT_API_BASE_URL = "http://localhost:8000";
const DEFAULT_AWS_REGION = "ap-south-1";

export function normalizeBaseUrl(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

interface RawConfigJson {
  apiUrl?: unknown;
  cognitoUserPoolId?: unknown;
  cognitoClientId?: unknown;
  awsRegion?: unknown;
  region?: unknown;
  environment?: unknown;
}

export async function loadRuntimeConfig(): Promise<DocPediaRuntimeConfig> {
  const envApiUrl = process.env.NEXT_PUBLIC_API_URL?.trim() ?? "";
  const envPoolId = process.env.NEXT_PUBLIC_COGNITO_USER_POOL_ID?.trim() ?? "";
  const envClientId = process.env.NEXT_PUBLIC_COGNITO_CLIENT_ID?.trim() ?? "";
  const envRegion = process.env.NEXT_PUBLIC_AWS_REGION?.trim() ?? "";

  let jsonConfig: RawConfigJson | null = null;

  const needsConfigJson =
    !envApiUrl || !envPoolId || !envClientId || !envRegion;

  if (needsConfigJson) {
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
      // /config.json is optional locally; fall back to env vars / defaults.
    }
  }

  const rawApiUrl =
    envApiUrl ||
    (typeof jsonConfig?.apiUrl === "string" ? jsonConfig.apiUrl.trim() : "") ||
    DEFAULT_API_BASE_URL;

  const cognitoUserPoolId =
    envPoolId ||
    (typeof jsonConfig?.cognitoUserPoolId === "string"
      ? jsonConfig.cognitoUserPoolId.trim()
      : "");

  const cognitoClientId =
    envClientId ||
    (typeof jsonConfig?.cognitoClientId === "string"
      ? jsonConfig.cognitoClientId.trim()
      : "");

  const awsRegion =
    envRegion ||
    (typeof jsonConfig?.awsRegion === "string"
      ? jsonConfig.awsRegion.trim()
      : typeof jsonConfig?.region === "string"
        ? jsonConfig.region.trim()
        : "") ||
    DEFAULT_AWS_REGION;

  const environment =
    (typeof jsonConfig?.environment === "string"
      ? jsonConfig.environment.trim()
      : "") || "local";

  return {
    apiUrl: normalizeBaseUrl(rawApiUrl),
    cognitoUserPoolId,
    cognitoClientId,
    awsRegion,
    environment,
  };
}
