# Investigator image for the full report's agent-driven diagnostics (root-cause
# analysis and code-quality evaluation). The agent CLI reads a run's captured
# evidence, mounted read-only at run time; the evidence was written by the
# agent under test, so the investigator runs here and never on the host.
# Nothing else from the host is mounted; the vendor key comes in through
# environment variables only.
#
# Built by skill_uplift.diagnostics (tag skill-uplift-investigator:<agent>):
#   AGENT_INSTALL_COMMAND  e.g. npm install -g "@anthropic-ai/claude-code@2.1.337"
#   AGENT_HOME             the CLI's config folder, e.g. /workspace/.claude
FROM node:22.16.0-bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        bash ca-certificates coreutils findutils git python3 tree \
    && rm -rf /var/lib/apt/lists/*

ARG AGENT_INSTALL_COMMAND
ARG AGENT_HOME
RUN test -n "$AGENT_INSTALL_COMMAND" && /bin/bash -lc "$AGENT_INSTALL_COMMAND"

# Non-root: Claude Code refuses to run its agent tools as root.
RUN useradd --uid 9999 --create-home agent \
    && mkdir -p /workspace "$AGENT_HOME" \
    && chown -R agent:agent /workspace
USER agent
WORKDIR /workspace
