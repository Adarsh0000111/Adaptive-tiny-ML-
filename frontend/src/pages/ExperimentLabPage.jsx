import { useState } from "react";
import { Activity, Cpu, FlaskConical, RefreshCw, ShieldAlert, ShieldCheck, Usb, Zap } from "lucide-react";

const scenarios = [
  { name: "DDoS", title: "DDoS traffic", note: "Distributed denial-of-service class" },
  { name: "Web_Attack", title: "Web attack", note: "Grouped web-attack packet samples" },
  { name: "Ransomware", title: "Ransomware", note: "Ransomware class samples" },
  { name: "Normal", title: "Normal traffic", note: "Benign reference samples" },
];

const label = (value) => value?.replaceAll("_", " ") || "—";
const pct = (value) => value == null ? "—" : `${(value * 100).toFixed(1)}%`;
const sensorValue = (value, unit, digits = 1) => value == null ? "Unavailable" : `${Number(value).toFixed(digits)}${unit}`;

export default function ExperimentLabPage({ backend }) {
  const [scenarioResult, setScenarioResult] = useState(null);
  const [runningScenario, setRunningScenario] = useState("");
  const [readingSensors, setReadingSensors] = useState(false);
  const [sensorMessage, setSensorMessage] = useState("");
  const [localError, setLocalError] = useState("");
  const sensor = backend.usbResult?.device_telemetry;
  const usbPort = backend.usbDevice?.ports?.find((port) => port.accessible);

  const runScenario = async (className) => {
    setRunningScenario(className);
    setLocalError("");
    const result = await backend.runAttackScenario(className, 12);
    if (result) setScenarioResult(result);
    else setLocalError(backend.error || "Could not replay the selected labeled samples.");
    setRunningScenario("");
  };

  const readSensors = async () => {
    setReadingSensors(true);
    setSensorMessage("");
    const result = await backend.runUsbReplay({ count: 1, sampleStart: 0 });
    setSensorMessage(result
      ? "Got a physical sensor snapshot from the ESP32. This one-row check also ran one known test sample through the board."
      : backend.error || "Sensor check failed. Confirm the correct firmware, USB connection, and serial port.");
    setReadingSensors(false);
  };

  return <>
    <div className="page-heading">
      <p className="eyebrow"><FlaskConical size={14} /> REPLAY LAB · LABELED TEST DATA + PHYSICAL USB SENSORS</p>
      <h1>Sensor &amp; attack lab</h1>
      <p>SARA chooses a model for each sample. A same-class replay may stay on one tier; to watch it adapt, try Normal then an attack class, or switch back.</p>
    </div>

    <div className="lab-safety-note">
      <ShieldCheck size={20} />
      <div><strong>Safe, labeled replay—not a live attack.</strong><p>Buttons replay saved held-out packet samples. With the ESP32 connected, it also runs its Low model for comparison; the OLED shows SARA’s selected model and prediction over USB. No attack traffic is sent, and physical sensor readings do not change when you choose a class.</p></div>
    </div>

    <div className="section-heading lab-section-heading"><div><h2>Choose a packet class</h2><p>Each run checks up to 12 labeled samples against all three models and SARA; when connected, it also sends those rows to the ESP32 over USB.</p></div></div>
    <div className="lab-scenario-grid">
      {scenarios.map((scenario) => <button className="panel lab-scenario-card" key={scenario.name} onClick={() => runScenario(scenario.name)} disabled={Boolean(runningScenario) || backend.status !== "connected"}>
        <span className="lab-scenario-icon">{scenario.name === "Normal" ? <ShieldCheck size={19} /> : <ShieldAlert size={19} />}</span>
        <span className="lab-scenario-copy"><strong>{scenario.title}</strong><small>{scenario.note}</small></span>
        <span className="lab-run-label">{runningScenario === scenario.name ? "Replaying…" : "Replay samples"}</span>
      </button>)}
    </div>
    {localError && <p className="lab-error" role="alert">{localError}</p>}

    <div className="section-heading lab-section-heading"><div><h2>Physical sensor check</h2><p>The ESP32 samples these sensors continuously; this button reads them during a one-row USB replay.</p></div><button className="secondary-button" onClick={readSensors} disabled={readingSensors || backend.usbRunning || !usbPort}>
      {readingSensors ? <RefreshCw size={15} className="lab-spin" /> : <Usb size={15} />}{readingSensors ? "Reading board…" : "Read sensors"}
    </button></div>
    {!usbPort && <div className="lab-info-note">Connect the ESP32-S3 using the project USB IDS firmware to read actual hardware values. Scenario replay still works without the board.</div>}
    {sensorMessage && <p className={sensor ? "lab-success" : "lab-error"} role="status">{sensorMessage}</p>}
    {sensor && <div className="panel lab-sensor-panel">
      <div className="lab-sensor-heading"><span><Activity size={17} /> Last USB sensor snapshot</span><small>{sensor.timestamp ? new Date(sensor.timestamp * 1000).toLocaleTimeString() : "time unavailable"} · {sensor.quality || "reported"}</small></div>
      <div className="lab-sensor-grid">
        <SensorReading title="Supply voltage" value={sensorValue(sensor.voltage_v, " V", 3)} source="INA219" />
        <SensorReading title="Current" value={sensorValue(sensor.current_a == null ? null : sensor.current_a * 1000, " mA", 1)} source="INA219" />
        <SensorReading title="Temperature" value={sensorValue(sensor.temperature_ambient_c, " °C")} source="DHT22" />
        <SensorReading title="Humidity" value={sensorValue(sensor.humidity_pct, "%")} source="DHT22" />
        <SensorReading title="Vibration" value={sensor.vibration ? "Detected" : "Quiet"} source="SW-420" />
        <SensorReading title="Movement" value={sensor.movement ? "Detected" : "Still"} source="MPU6500" />
        <SensorReading title="Acceleration" value={[sensor.accel_x_g, sensor.accel_y_g, sensor.accel_z_g].some((v) => v == null) ? "Unavailable" : `${Number(sensor.accel_x_g).toFixed(2)}, ${Number(sensor.accel_y_g).toFixed(2)}, ${Number(sensor.accel_z_g).toFixed(2)} g`} source="MPU6500 X/Y/Z" />
        <SensorReading title="Board alert" value={sensor.alert ? "Active" : "Normal"} source="Firmware output" />
      </div>
      <p className="lab-footnote"><Zap size={14} /> Real environmental and movement readings are context only. Only qualified INA219 supply readings can block ESP32 execution; sensor changes are never labeled as network attacks.</p>
    </div>}

    {scenarioResult && <>
      <div className="section-heading lab-section-heading"><div><h2>{label(scenarioResult.class_name)} replay results</h2><p>{scenarioResult.samples} labeled held-out samples · source: {scenarioResult.source}</p></div></div>
      <div className="lab-result-cards">
        <MetricCard title="SARA-selected accuracy" value={pct(scenarioResult.selected_model_accuracy)} note="Chosen tier prediction vs known label" />
        <MetricCard title="Current SARA model" value={tierLabel(scenarioResult.results?.at(-1)?.selected_model)} note="Selected for the latest replay sample" />
        <MetricCard title="Tier changes" value={scenarioResult.switch_count} note="Observed within this replay sequence" />
        {Object.entries(scenarioResult.model_accuracy || {}).map(([tier, accuracy]) => <MetricCard key={tier} title={`${tierLabel(tier)} model accuracy`} value={pct(accuracy)} note="On this selected sample subset" />)}
      </div>
      {scenarioResult.esp32_replay ? <div className="panel lab-switch-panel"><h3><Cpu size={16} /> ESP32-S3 OLED status</h3><p className="lab-footnote">For every row, the OLED shows the tier SARA selected (Low, Medium, or High) and that selected model’s prediction. The board’s own Low-tier result is listed separately for comparison.</p><div className="lab-switch-row"><strong>Board</strong><span>{scenarioResult.esp32_replay.port} · {scenarioResult.esp32_replay.oled_display_updates} OLED updates</span><small>ESP32 Low-tier match rate: {pct(scenarioResult.esp32_replay.accuracy)}</small></div>{scenarioResult.results?.map((row) => <div className="lab-switch-row" key={`board-${row.sample_index}`}><strong>Sample {row.sample_index} · true {label(row.true_label)}</strong><span>OLED: {tierLabel(row.selected_model)} · {label(row.selected_prediction)}</span><small>ESP32 Low prediction: {label(row.esp32_low_prediction)} · {row.esp32_low_correct ? "matched" : "different"} from known label</small></div>)}</div> : scenarioResult.esp32_replay_error ? <div className="lab-info-note">Laptop SARA replay completed. ESP32 OLED was not updated: {scenarioResult.esp32_replay_error}</div> : <div className="lab-info-note">Laptop SARA replay completed. No accessible ESP32 USB board was found, so the OLED was not updated.</div>}
      {scenarioResult.model_switches?.length > 0 ? <div className="panel lab-switch-panel"><h3><Cpu size={16} /> SARA model-switch log</h3>{scenarioResult.model_switches.map((change, index) => <div className="lab-switch-row" key={`${change.sample_index}-${index}`}><strong>Sample {change.sample_index}</strong><span>{tierLabel(change.from)} to {tierLabel(change.to)}</span><small>{change.reason}</small></div>)}</div> : <div className="lab-info-note">SARA kept the same tier for this sequence. Clicking a class alone does not force a switch; try Normal followed by DDoS or Ransomware to change the traffic pattern.</div>}
      <div className="panel lab-table-panel"><h3>Per-sample predictions</h3><div className="lab-table-wrap"><table className="lab-table"><thead><tr><th>Test row</th><th>Known label</th><th>Low model</th><th>Medium</th><th>High CNN</th><th>SARA used</th><th>Selected result</th><th>Match</th></tr></thead>
        <tbody>{scenarioResult.results?.map((row) => <tr key={row.sample_index}><td>{row.sample_index}</td><td>{label(row.true_label)}</td><td>{label(row.model_predictions?.lightweight)}</td><td>{label(row.model_predictions?.medium)}</td><td>{label(row.model_predictions?.heavy)}</td><td>{tierLabel(row.selected_model)}</td><td>{label(row.selected_prediction)}</td><td className={row.selected_correct ? "lab-match" : "lab-miss"}>{row.selected_correct ? "Correct" : "Different"}</td></tr>)}</tbody>
      </table></div></div>
      <div className="lab-info-note">This sample subset is a demonstration, not a replacement for the full held-out metrics on the Model Tiers page. Live network packets have no ground-truth labels, so their predictions cannot be confirmed as correct from the dashboard alone.</div>
    </>}
  </>;
}

function SensorReading({ title, value, source }) {
  return <div className="lab-sensor-reading"><span>{title}</span><strong>{value}</strong><small>{source}</small></div>;
}

function MetricCard({ title, value, note }) {
  return <article className="panel lab-result-card"><small>{title}</small><strong>{value}</strong><span>{note}</span></article>;
}

function tierLabel(tier) {
  return ({ lightweight: "Low / ESP32 tier", medium: "Medium / Random Forest", heavy: "High / 1D CNN", remote: "Remote" })[tier] || tier || "—";
}
