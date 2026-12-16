import { displayToken } from "../logic";
import type { GenerateResult, ReproMetadata } from "../types";
import { Help } from "./Help";
import { CategoryTag } from "./CategoryTag";

interface Props {
  prompt: string;
  result: GenerateResult;
  repro: ReproMetadata | null | undefined;
}

export function OutputView({ prompt, result, repro }: Props) {
  const ids = repro?.input_token_ids;
  const maxProb = Math.max(...result.next_token_top_k.map((t) => t.prob), 0.0001);
  return (
    <section className="output">
      <div className="card">
        <div className="card-head">
          <h3>Model output</h3>
          <CategoryTag category="measured" />
          <Help term="categories" />
        </div>
        <p className="generated">
          <span className="prompt-echo">{prompt}</span>
          <span className="completion">{result.output_text}</span>
        </p>
        <p className="muted small">{result.output_token_ids.length} new tokens generated.</p>
      </div>

      <div className="card">
        <div className="card-head">
          <h3>
            Input tokens <Help term="tokens" />
          </h3>
          <span className="muted small">{result.input_tokens.length} tokens</span>
        </div>
        <ol className="tokens">
          {result.input_tokens.map((tok, i) => (
            <li key={i} className="token" title={`position ${i}${ids?.[i] !== undefined ? `, token id ${ids[i]}` : ""}: ${JSON.stringify(tok)}`}>
              <span className="token-pos">{i}</span>
              <span className="token-text">{displayToken(tok)}</span>
            </li>
          ))}
        </ol>
      </div>

      <div className="card">
        <div className="card-head">
          <h3>
            Next-token probabilities <Help term="topK" />
          </h3>
          <CategoryTag category="measured" />
        </div>
        <p className="muted small">After the last input token (position {result.input_tokens.length - 1}).</p>
        <ul className="topk">
          {result.next_token_top_k.map((t) => (
            <li key={`${t.token_id}-${t.token}`}>
              <span className="topk-token" title={`token id ${t.token_id}`}>{displayToken(t.token)}</span>
              <span className="topk-bar">
                <span style={{ width: `${(t.prob / maxProb) * 100}%` }} />
              </span>
              <span className="topk-prob">{(t.prob * 100).toFixed(1)}%</span>
            </li>
          ))}
        </ul>
      </div>

      {repro && (
        <details className="card">
          <summary>
            Reproducibility details <Help term="repro" />
          </summary>
          <table className="kv small">
            <tbody>
              <tr><td>Model</td><td>{repro.model_id} @ {repro.model_revision.slice(0, 10)}</td></tr>
              <tr><td>Transcoders</td><td>{repro.transcoder_set_id} @ {repro.transcoder_revision.slice(0, 10)}</td></tr>
              <tr><td>Load</td><td>{repro.dtype}, lazy encoder {String(repro.lazy_encoder)}, lazy decoder {String(repro.lazy_decoder)}, offload {repro.offload}</td></tr>
              {repro.generation && (
                <tr>
                  <td>Generation</td>
                  <td>
                    max_new_tokens {repro.generation.max_new_tokens}, temperature {repro.generation.temperature}, top_p {repro.generation.top_p}, seed {repro.generation.seed}
                  </td>
                </tr>
              )}
              <tr><td>Tokenizer</td><td>{repro.tokenizer_repo}</td></tr>
              <tr><td>Input token ids</td><td className="mono">[{repro.input_token_ids.join(", ")}]</td></tr>
              <tr><td>Worker</td><td>{repro.worker_id} on {repro.device_name}</td></tr>
              <tr>
                <td>Software</td>
                <td>
                  {Object.entries(repro.software)
                    .filter(([, v]) => v)
                    .map(([k, v]) => `${k} ${v}`)
                    .join(", ")}
                </td>
              </tr>
            </tbody>
          </table>
        </details>
      )}
    </section>
  );
}
