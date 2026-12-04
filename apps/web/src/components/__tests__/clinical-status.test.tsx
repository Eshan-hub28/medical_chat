import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import HomePage from "@/app/page";

describe("DocPedia Clinical Workspace Status Page", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it("renders accessible workspace landmarks, SR-6 disclaimer, and backend health status", async () => {
    const mockHealth = {
      status: "ok",
      service: "docpedia-api",
      version: "0.1.0",
      environment: "local",
      aws_region: "ap-south-1",
      models: {
        fast_model: "in.anthropic.claude-haiku-4-5-20251001-v1:0",
        answer_model: "in.anthropic.claude-haiku-4-5-20251001-v1:0",
        embedding_model: "amazon.titan-embed-text-v2:0",
      },
      advisory_only: true,
      disclaimer:
        "Advisory only (SR-6): DocPedia is a clinical decision-support and reference tool.",
    };

    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => mockHealth,
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<HomePage />);

    // Accessible landmarks and skip link
    expect(
      screen.getByRole("link", { name: /skip to main clinical workspace/i })
    ).toBeInTheDocument();
    expect(screen.getByRole("banner")).toBeInTheDocument();
    expect(
      screen.getByRole("navigation", { name: /workspace navigation/i })
    ).toBeInTheDocument();
    expect(screen.getByRole("main")).toBeInTheDocument();
    expect(
      screen.getByRole("complementary", {
        name: /evidence and safety guardrails/i,
      })
    ).toBeInTheDocument();

    // SR-6 advisory-only clinical disclaimer
    expect(
      screen.getByText(/clinical decision-support disclaimer \(sr-6\)/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/all outputs are advisory only and do not replace clinical judgment/i)
    ).toBeInTheDocument();

    // Wait for GET /health response to render
    await waitFor(() => {
      expect(screen.getByText(/status: ok/i)).toBeInTheDocument();
    });

    expect(fetchMock).toHaveBeenCalledWith(
      "http://localhost:8000/health",
      expect.objectContaining({ method: "GET" })
    );
    expect(screen.getByText(/environment: local/i)).toBeInTheDocument();
    expect(screen.getByText(/aws region: ap-south-1/i)).toBeInTheDocument();
    expect(
      screen.getAllByText("in.anthropic.claude-haiku-4-5-20251001-v1:0").length
    ).toBeGreaterThanOrEqual(1);
    expect(screen.getByText("amazon.titan-embed-text-v2:0")).toBeInTheDocument();
  });

  it("shows a graceful error alert when GET /health fails", async () => {
    const fetchMock = vi.fn().mockRejectedValue(new Error("Connection refused"));
    vi.stubGlobal("fetch", fetchMock);

    render(<HomePage />);

    await waitFor(() => {
      expect(screen.getByText(/backend api unreachable/i)).toBeInTheDocument();
    });

    expect(screen.getByText(/connection refused/i)).toBeInTheDocument();
  });
});
