// Executed from the external output tmp directory with the bundled artifact tool.
import fs from "node:fs/promises";
import path from "node:path";

const [root, bundle] = process.argv.slice(2);
if (!root || !bundle) throw new Error("Expected output root and dependency bundle");
const link = path.join(root, "tmp", "node_modules");
const target = path.join(bundle, "node", "node_modules");
try {
  await fs.symlink(target, link, "junction");
} catch (error) {
  if (error.code !== "EEXIST" || await fs.realpath(link) !== await fs.realpath(target)) throw error;
}
const { Workbook, SpreadsheetFile } = await import("@oai/artifact-tool");
const tables = JSON.parse(await fs.readFile(path.join(root, "summary_tables.json"), "utf8"));
const workbook = Workbook.create();
const titles = {
  mean: "Mean E2E latency (s)", p50: "p50 E2E latency (s)",
  p90: "p90 E2E latency (s)", p99: "p99 E2E latency (s)",
  slo5: "SLO5 attainment", slo10: "SLO10 attainment",
  mean_total_wait: "Mean total waiting (s)", mean_dit: "Mean DiT service (s)",
  mean_vae: "Mean VAE service (s)", mean_gpu_seconds: "Execution GPU-seconds / request",
  mean_ownership: "Ownership GPU-seconds / request", completed_count: "Completed requests",
  queue_free_fraction: "Queue-free request fraction",
};
for (const table of tables) {
  const sheet = workbook.worksheets.add(table.name);
  sheet.showGridLines = false;
  sheet.getRange("A1:C9").format.font.name = "Arial";
  sheet.getRange("A1:C9").format.font.size = 11;
  sheet.getRange("A1:C9").format.columnWidth = 36;
  sheet.getRange("A1:C9").format.rowHeight = 25;
  sheet.getRange("A2").values = [[titles[table.name]]];
  sheet.getRange("A2").format.font.bold = true;
  sheet.getRange("A4:C7").values = table.values;
  sheet.getRange("A4:C4").format.fill = "#303E40";
  sheet.getRange("A4:C4").format.font.color = "#FFFFFF";
  sheet.getRange("A4:C4").format.font.bold = true;
  sheet.getRange("A5:A7").setNumberFormat('0.00" req/s"');
  const percentage = ["slo5", "slo10", "queue_free_fraction"].includes(table.name);
  sheet.getRange("B5:C7").setNumberFormat(
    percentage ? "0.00%" : table.name === "completed_count" ? "0" : "0.000000"
  );
  sheet.getRange("A9").values = [["Source: analysis/metrics.csv; 128 requests, 2 x 8 A100."]];
}
workbook.recalculate();
const previews = path.join(root, "tmp", "excel_previews");
await fs.mkdir(previews, {recursive: true});
for (const table of tables) {
  const actual = workbook.worksheets.getItem(table.name).getRange("A4:C7").values;
  if (JSON.stringify(actual) !== JSON.stringify(table.values)) {
    throw new Error(`Workbook/source mismatch: ${table.name}`);
  }
  const preview = await workbook.render({sheetName: table.name, range: "A1:C9", scale: 1, format: "png"});
  await fs.writeFile(path.join(previews, `${table.name}.png`), new Uint8Array(await preview.arrayBuffer()));
}
const inspection = await workbook.inspect({kind: "sheet", include: "id,name"});
await fs.writeFile(path.join(root, "tmp", "excel_inspection.json"), JSON.stringify(inspection));
const file = await SpreadsheetFile.exportXlsx(workbook);
await file.save(path.join(root, "summary.xlsx"));
console.log(`Exported ${tables.length} metric sheets; numeric cells verified.`);
