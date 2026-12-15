import { useCallback, useRef, useState } from "react";
import { featureSource, type InspectorSelection } from "../linking";
import type { ExtractFeaturesResult, JobInfo } from "../types";
import { ActivationInspector } from "./ActivationInspector";
import { FeatureExplorer } from "./FeatureExplorer";

interface Props {
  experimentId: string;
  prompt: string;
  /** Newest succeeded capture_activations job of the experiment, if any. */
  captureJob?: JobInfo | null;
  /** Newest succeeded extract_features job of the experiment, if any. */
  featuresJob?: JobInfo | null;
  transcoderSetId?: string | null;
}

/**
 * The Activation inspector and the Feature explorer of one experiment, with the state they share so each
 * can point at the other: the capture job, the inspector's component/layer/position, the loaded extraction
 * and the selected feature. Mount with key={experimentId} so everything resets per experiment.
 */
export function LinkedAnalysis({ experimentId, prompt, captureJob: initialCapture, featuresJob, transcoderSetId }: Props) {
  const [captureJob, setCaptureJob] = useState<JobInfo | null>(initialCapture ?? null);
  const [captureRequest, setCaptureRequest] = useState(0);
  const [selection, setSelection] = useState<InspectorSelection>({ component: "resid_pre", layer: null, position: null });
  const [extraction, setExtraction] = useState<{ job: JobInfo; result: ExtractFeaturesResult } | null>(null);
  const [selectedFeature, setSelectedFeature] = useState<string | null>(null);
  const inspectorRef = useRef<HTMLDivElement>(null);
  const featuresRef = useRef<HTMLDivElement>(null);

  const scrollTo = (el: HTMLElement | null) => el?.scrollIntoView({ behavior: "smooth", block: "start" });

  const onResult = useCallback((job: JobInfo, result: ExtractFeaturesResult) => setExtraction({ job, result }), []);

  return (
    <>
      <div ref={inspectorRef}>
        <ActivationInspector
          experimentId={experimentId}
          prompt={prompt}
          captureJob={captureJob}
          onCaptured={setCaptureJob}
          captureRequest={captureRequest}
          selection={selection}
          onSelectionChange={setSelection}
          extraction={extraction}
          onSelectFeature={(key) => {
            setSelectedFeature(key);
            scrollTo(featuresRef.current);
          }}
        />
      </div>
      <div ref={featuresRef}>
        <FeatureExplorer
          experimentId={experimentId}
          prompt={prompt}
          initialJob={featuresJob}
          transcoderSetId={transcoderSetId ?? null}
          selectedKey={selectedFeature}
          onSelectKey={setSelectedFeature}
          onResult={onResult}
          captureJob={captureJob}
          onShowSource={(layer, position) => {
            setSelection(featureSource(layer, position));
            scrollTo(inspectorRef.current);
          }}
          onRequestCapture={() => {
            setCaptureRequest((n) => n + 1);
            scrollTo(inspectorRef.current);
          }}
        />
      </div>
    </>
  );
}
