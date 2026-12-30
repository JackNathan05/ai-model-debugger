import { Suspense, lazy, useCallback, useEffect, useRef, useState } from "react";
import { featureSource, type InspectorSelection } from "../linking";
import type { ActivationComponent, AttributeResult, ExtractFeaturesResult, JobInfo } from "../types";
import { featureKey } from "../features";
import { ActivationInspector } from "./ActivationInspector";
import type { GraphHighlight } from "../circuits";
import { CircuitPanel } from "./CircuitPanel";
import { PlanPanel } from "./PlanPanel";
import { FeatureExplorer } from "./FeatureExplorer";
import { useReportProgress } from "./modeContext";

// Cytoscape is large, so the graph view loads only when an experiment is open.
const AttributionGraph = lazy(() => import("./AttributionGraph").then((m) => ({ default: m.AttributionGraph })));

interface Props {
  experimentId: string;
  prompt: string;
  /** Newest succeeded capture_activations job of the experiment, if any. */
  captureJob?: JobInfo | null;
  /** Newest succeeded extract_features job of the experiment, if any. */
  featuresJob?: JobInfo | null;
  /** Newest succeeded attribute job of the experiment, if any. */
  attributeJob?: JobInfo | null;
  transcoderSetId?: string | null;
  /** The captured value this feature set reads. */
  reads?: ActivationComponent;
  /** Select this feature in the Feature explorer (from the Intervention laboratory). The nonce re-triggers it. */
  openFeature?: { layer: number; feature: number; nonce: number } | null;
}

/**
 * The Activation inspector and the Feature explorer of one experiment, with the state they share so each
 * can point at the other: the capture job, the inspector's component/layer/position, the loaded extraction
 * and the selected feature. Mount with key={experimentId} so everything resets per experiment.
 */
export function LinkedAnalysis({ experimentId, prompt, captureJob: initialCapture, featuresJob, attributeJob, transcoderSetId, reads = "mlp_in", openFeature }: Props) {
  const [captureJob, setCaptureJob] = useState<JobInfo | null>(initialCapture ?? null);
  const [captureRequest, setCaptureRequest] = useState(0);
  const [selection, setSelection] = useState<InspectorSelection>({ component: "resid_pre", layer: null, position: null });
  const [extraction, setExtraction] = useState<{ job: JobInfo; result: ExtractFeaturesResult } | null>(null);
  const [selectedFeature, setSelectedFeature] = useState<string | null>(null);
  const inspectorRef = useRef<HTMLDivElement>(null);
  const featuresRef = useRef<HTMLDivElement>(null);
  const graphRef = useRef<HTMLDivElement>(null);
  const [graphFocus, setGraphFocus] = useState<{ layer: number; feature: number; nonce: number } | null>(null);

  const [graph, setGraph] = useState<{ job: JobInfo; result: AttributeResult } | null>(null);
  const [highlight, setHighlight] = useState<(GraphHighlight & { nonce: number }) | null>(null);

  const scrollTo = (el: HTMLElement | null) => el?.scrollIntoView({ behavior: "smooth", block: "start" });

  useEffect(() => {
    if (!openFeature) return;
    setSelectedFeature(featureKey(openFeature.layer, openFeature.feature));
    scrollTo(featuresRef.current);
  }, [openFeature]);

  // Progress for the "What next?" guide, from state this component holds anyway.
  const report = useReportProgress();
  useEffect(() => {
    if (captureJob) report(experimentId, { captured: true });
  }, [captureJob, experimentId, report]);
  useEffect(() => {
    if (extraction) report(experimentId, { featuresExtracted: true });
  }, [extraction, experimentId, report]);
  useEffect(() => {
    if (selectedFeature) report(experimentId, { featureInspected: true });
  }, [selectedFeature, experimentId, report]);

  const onResult = useCallback((job: JobInfo, result: ExtractFeaturesResult) => setExtraction({ job, result }), []);

  return (
    <>
      <div ref={inspectorRef}>
        <ActivationInspector
          reads={reads}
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
      <div ref={featuresRef} id="panel-features">
        <FeatureExplorer
          reads={reads}
          experimentId={experimentId}
          prompt={prompt}
          initialJob={featuresJob}
          transcoderSetId={transcoderSetId ?? null}
          selectedKey={selectedFeature}
          onSelectKey={setSelectedFeature}
          onResult={onResult}
          captureJob={captureJob}
          onShowSource={(layer, position) => {
            setSelection(featureSource(layer, position, reads));
            scrollTo(inspectorRef.current);
          }}
          onRequestCapture={() => {
            setCaptureRequest((n) => n + 1);
            scrollTo(inspectorRef.current);
          }}
          onShowInGraph={(layer, feature) => {
            setGraphFocus((f) => ({ layer, feature, nonce: (f?.nonce ?? 0) + 1 }));
            scrollTo(graphRef.current);
          }}
        />
      </div>
      <div ref={graphRef} id="panel-graph">
        <Suspense fallback={<p className="muted small">Loading the graph view...</p>}>
          <AttributionGraph
            experimentId={experimentId}
            prompt={prompt}
            initialJob={attributeJob}
            transcoderSetId={transcoderSetId ?? null}
            focusFeature={graphFocus}
            onGraphShown={(job, result) => setGraph({ job, result })}
            highlight={highlight}
            onOpenFeature={(layer, feature) => {
              setSelectedFeature(featureKey(layer, feature));
              scrollTo(featuresRef.current);
            }}
          />
        </Suspense>
      </div>
      <CircuitPanel
        experimentId={experimentId}
        prompt={prompt}
        graph={graph}
        transcoderSetId={transcoderSetId ?? null}
        onShowInGraph={(h) => {
          setHighlight((old) => ({ ...h, nonce: (old?.nonce ?? 0) + 1 }));
          scrollTo(graphRef.current);
        }}
        onOpenFeature={(layer, feature) => {
          setSelectedFeature(featureKey(layer, feature));
          scrollTo(featuresRef.current);
        }}
      />
      <PlanPanel
        experimentId={experimentId}
        prompt={prompt}
        graph={graph}
        onOpenFeature={(layer, feature) => {
          setSelectedFeature(featureKey(layer, feature));
          scrollTo(featuresRef.current);
        }}
      />
    </>
  );
}
