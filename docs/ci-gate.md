# CI eval gate and production promote gate

## Pull request dev eval gate

Every pull request runs `eval/ci/run_dev_gate.py` on the 130-case dev set (`eval/m2/dev.jsonl`, 120 answerable cases and 10 unsupported cases). The gate refuses to run on the frozen test set (`eval/m2/test.jsonl`).

It checks Recall@5 and MRR@10 against `eval/ci/dev_baseline.json` (weighted RRF, semantic weight 0.1, k = 60: Recall@5 0.8833, MRR@10 0.7723). The job fails if either metric drops by more than 3 percentage points (0.03).

### Avoiding Cloudflare free-quota burn

The gate is cache-only. Query embeddings for all 130 dev queries are committed in `eval/ci/dev_query_embeddings.json.gz`, keyed by `sha256(model + "\n" + query)`. The gate never calls Cloudflare Workers AI.

If a dev query is missing from the cache, or differs from the query saved in its dev trace, the gate fails. To fix that, refresh the cache offline under the tracked Cloudflare budget, which leaves at least 3,000 neurons a day for live search, then commit the updated cache and traces.

### Fork pull requests

Fork pull requests do not receive repository secrets. The `dev-eval-gate` job runs in deterministic mode (`--source traces`) on forks, which verifies the app's fusion logic against the committed dev candidate traces without secrets.

### Repository secrets for live read-only DB mode

The same-repository job runs `--source db` against live read-only Supabase vectors. If `SUPABASE_DB_URL` is missing, the gate fails instead of falling back to saved traces. Add this repository secret in GitHub Settings -> Secrets and variables -> Actions:

- `SUPABASE_DB_URL` (read-only transaction enforced by `ReadOnlyStore`)

The gate needs no Cloudflare secrets.

## Production promote gate (manual captain setup)

Automatic production promotion is not changed by this repo because it requires a Vercel project setting that only the account owner controls. To add the production promote gate:

1. In Vercel (`srini5` team, project `bingo`), open Project Settings -> Git and turn off automatic production deployment on pushes to `main` (or set Ignored Build Step so only workflow-triggered deploys promote).
2. Add GitHub Actions secrets `VERCEL_TOKEN`, `VERCEL_ORG_ID`, and `VERCEL_PROJECT_ID`.
3. Add a `deploy-production` workflow triggered on pushes to `main`:
   - Create a staged production deployment and capture its URL. This deployment uses production settings but is not assigned to the production domains:
     ```bash
     vercel deploy --prod --skip-domain > deployment-url.txt
     ```
   - Run the 130-case dev eval gate (`eval/ci/run_dev_gate.py --source db`) and a smoke test against the staged deployment URL.
   - Only if every check passes, promote that exact deployment:
     ```bash
     vercel promote "$(cat deployment-url.txt)"
     ```
   - If the gate fails or a provider is down, fail the workflow, do not promote, and leave the current production deployment live.

See the [Vercel deploy documentation](https://vercel.com/docs/cli/deploy) for `--skip-domain` and the [Vercel promote documentation](https://vercel.com/docs/cli/promote) for promoting a staged production deployment. Promoting a preview deployment instead creates a new production build.

## Workflow job to add to `.github/workflows/ci.yml`

The local `gh` token lacks the `workflow` scope, so add this job to `.github/workflows/ci.yml` (and include `eval/ci` in the lint step):

```yaml
  dev-eval-gate:
    runs-on: ubuntu-latest
    needs: test
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v6
        with:
          python-version: "3.13"
      - name: Install (locked)
        run: uv sync --frozen
      - name: Dev retrieval eval gate (deterministic on fork PRs)
        if: ${{ github.event_name == 'pull_request' && github.event.pull_request.head.repo.full_name != github.repository }}
        run: uv run python eval/ci/run_dev_gate.py --source traces
      - name: Dev retrieval eval gate (130 dev cases, cached embeddings)
        if: ${{ !(github.event_name == 'pull_request' && github.event.pull_request.head.repo.full_name != github.repository) }}
        env:
          SUPABASE_DB_URL: ${{ secrets.SUPABASE_DB_URL }}
        run: uv run python eval/ci/run_dev_gate.py --source db
```
