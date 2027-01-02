import { promises as fs, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

describe("data loaders without a web/data snapshot", () => {
  beforeEach(() => {
    vi.resetModules();
    // The loaders resolve data/ from the working directory at import time.
    vi.spyOn(process, "cwd").mockReturnValue(mkdtempSync(path.join(tmpdir(), "web-data-missing-")));
  });

  afterEach(() => {
    vi.unstubAllEnvs();
    vi.restoreAllMocks();
  });

  it("keeps research exports out of the default forecast", async () => {
    const { loadCalendar, loadSlate } = await import("@/lib/data");
    const reads = vi.spyOn(fs, "readFile").mockRejectedValue(new Error("missing"));
    vi.stubEnv("ORACLE_RESEARCH_PREVIEW", undefined);
    await loadSlate();
    await loadCalendar();
    expect(
      reads.mock.calls.map(([file]) => (typeof file === "string" ? path.basename(file) : "")),
    ).toEqual(["slate-2027.json"]);
    reads.mockClear();
    vi.stubEnv("ORACLE_RESEARCH_PREVIEW", "1");
    await loadSlate();
    await loadCalendar();
    expect(
      reads.mock.calls.map(([file]) => (typeof file === "string" ? path.basename(file) : "")),
    ).toContain("stages.json");
    expect(
      reads.mock.calls.map(([file]) => (typeof file === "string" ? path.basename(file) : "")),
    ).toContain("calendar-2027.json");
  });

  it("returns null so the pages render the empty state", async () => {
    const {
      loadCalendar,
      loadHistory,
      loadSlate,
      loadModelMeta,
      loadMovie,
      loadMovies,
      loadOraclePredictions,
    } = await import("@/lib/data");

    expect(await loadHistory(false)).toBeNull();
    expect(await loadHistory(true)).toBeNull();
    expect(await loadCalendar()).toBeNull();
    expect(await loadSlate()).toBeNull();
    expect(await loadMovies()).toBeNull();
    expect(await loadOraclePredictions()).toBeNull();
    expect(await loadModelMeta()).toBeNull();
    expect(await loadMovie(1)).toBeNull();
  });
});
