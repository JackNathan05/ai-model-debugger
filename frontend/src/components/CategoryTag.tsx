import { CATEGORIES, LABEL_MARK, type Category } from "../categories";
import { authorMark } from "../descriptions";
import type { FeatureLabel } from "../types";

/** A small tag naming the §10.5 category of a panel or a number. The same in both modes. */
export function CategoryTag({ category, compact }: { category: Category; compact?: boolean }) {
  const c = CATEGORIES[category];
  return (
    <span className={`ctag ctag-${category}${compact ? " ctag-compact" : ""}`} title={`${c.name}: ${c.description}`}>
      {c.name}
    </span>
  );
}

/** The "Claude-written, not verified" marking next to a feature description, or who wrote or confirmed it. */
export function LabelMark({ label }: { label?: FeatureLabel | null }) {
  const person = authorMark(label);
  if (person) return <span className="label-mark label-mark-person">{person}</span>;
  return (
    <span className="label-mark" title={CATEGORIES.generated.description}>
      {LABEL_MARK}
    </span>
  );
}
