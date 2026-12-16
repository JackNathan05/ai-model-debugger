import { CATEGORIES, LABEL_MARK, type Category } from "../categories";

/** A small tag naming the §10.5 category of a panel or a number. The same in both modes. */
export function CategoryTag({ category, compact }: { category: Category; compact?: boolean }) {
  const c = CATEGORIES[category];
  return (
    <span className={`ctag ctag-${category}${compact ? " ctag-compact" : ""}`} title={`${c.name}: ${c.description}`}>
      {c.name}
    </span>
  );
}

/** The "Claude-written, not verified" marking next to a feature description. */
export function LabelMark() {
  return (
    <span className="label-mark" title={CATEGORIES.generated.description}>
      {LABEL_MARK}
    </span>
  );
}
