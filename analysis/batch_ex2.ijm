// Batch wrapper for Exercise 2 (headless-safe: no RoiManager).
// Segment DAPI (ch1) -> measure phalloidin (ch2) intensity per nucleus.
// Usage: fiji --headless -macro batch_ex2.ijm "/path/to/folder/"

input_dir = getArgument();
if (input_dir == "") exit("No folder argument provided.");
if (!endsWith(input_dir, "/")) input_dir = input_dir + "/";

output_csv = input_dir + "ex2_results.csv";

list = getFileList(input_dir);
run("Clear Results");

for (k = 0; k < list.length; k++) {
    name = list[k];
    if (!endsWith(toLowerCase(name), ".tif")) continue;
    if (startsWith(name, ".")) continue;

    open(input_dir + name);
    raw = getImageID();
    fname = getTitle();
    print("Processing: " + fname);

    // --- duplicate ch2 (phalloidin) to use as measurement target ---
    selectImage(raw);
    Stack.setChannel(2);
    run("Duplicate...", "title=phalloidin_target");

    // --- duplicate ch1 (DAPI), filter, threshold ---
    selectImage(raw);
    Stack.setChannel(1);
    run("Duplicate...", "title=dapi_mask");
    run("Median...", "radius=1");
    setAutoThreshold("Otsu dark");
    run("Convert to Mask");

    // --- measure phalloidin intensity inside each nucleus via redirect ---
    run("Set Measurements...",
        "area mean min max integrated redirect=phalloidin_target decimal=3");

    rows_before = nResults;
    selectImage("dapi_mask");
    run("Analyze Particles...",
        "size=2500-Infinity pixel exclude display");

    // tag rows with source filename
    for (r = rows_before; r < nResults; r++) {
        setResult("Source", r, fname);
    }

    // cleanup
    selectImage("dapi_mask"); close();
    selectImage("phalloidin_target"); close();
    selectImage(raw); close();
}

updateResults();
saveAs("Results", output_csv);
print("Total rows: " + nResults);
print("Saved: " + output_csv);

run("Quit");
