import { cloudflareTest } from "@cloudflare/vitest-plugin";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [cloudflareTest({
    main: "./test/fixture-worker.ts",
    wrangler: { configPath: "./wrangler.jsonc" },
    miniflare: { bindings: {
      AUTH_KEY: "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
      ADMIN_KEY: "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE=",
      OWNER_KEY: btoa(String.fromCharCode(...Array(32).fill(2))),
      ARCHIVE_EPOCH: "a".repeat(64),
      ARCHIVE_SCHEMA_INITIALIZED: "",
      ACCOUNT_GUARD: "workers-free-exclusive-r2-standard",
      ACCOUNT_GUARD_UNTIL: new Date(Date.now()+34*86_400_000).toISOString(),
    } },
  })],
  test: { testTimeout: 15_000 },
});
