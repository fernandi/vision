// Railway Infrastructure as Code: replaces railway.toml (Config as Code), which Railway
// stops reading on 2027-01-01.
//
// Railway does NOT read this file during deploys: the CLI applies it to the project this
// folder is linked to (`railway link`), with `railway config plan` then `railway config apply`.
// Before the first apply on a service that still uses railway.toml, clear its Config File
// path: `railway config migrate cutover`. Delete railway.toml from git only after that.
//
// What railway.toml did, and where it goes now:
//   builder = "dockerfile"        → automatic: Railway always builds with a root Dockerfile
//   restartPolicyType = on_failure → Railway's default restart policy
//   healthcheck /health, 300 s     → below. While the new container loads the models and the
//                                    indexes (~1–3 min), the previous one keeps serving.
import { defineRailway, project, service } from "railway/iac";

// This repository manages only its own service in the environment.
// See https://docs.railway.com/infrastructure-as-code#multi-repo-projects
export const partial = "web";

export default defineRailway(() => {
  const web = service("web", {
    healthcheck: "/health",
    healthcheckTimeout: 300,
  });
  return project("glane", {
    resources: [web],
  });
});
