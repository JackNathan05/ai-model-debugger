import type { ModelCheck, TranscoderSetSpec } from "../types";

export const CHECK_LABEL: Record<ModelCheck, string> = {
  checked: "Checked",
  runs: "Runs correctly, limits not checked",
  not_checked: "Not checked",
};

const CHECK_TEXT: Record<ModelCheck, string> = {
  checked: "This model passed the app's own check, so its tests can be called supported.",
  runs: "The app runs this model correctly. But the rules for \"supported\" did not prove strict enough on it, so its tests end at \"partially supported\" at most.",
  not_checked: "The app was never checked on this model, or the check failed. Results may be wrong. No test on it can end higher than \"partially supported\".",
};

/** The label of ADR-014, shown wherever a model is chosen. */
export function ModelCheckNote({ set }: { set: TranscoderSetSpec }) {
  const check = set.check ?? "not_checked";
  return (
    <p className={check === "checked" ? "small muted" : "note small"} role={check === "not_checked" ? "alert" : undefined}>
      <strong>{CHECK_LABEL[check]}{set.checked_on ? ` (${set.checked_on})` : ""}.</strong> {CHECK_TEXT[check]}
    </p>
  );
}
