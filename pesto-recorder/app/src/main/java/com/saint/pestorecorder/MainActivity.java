package com.saint.pestorecorder;

import android.Manifest;
import android.app.Activity;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.Editable;
import android.text.InputType;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Locale;

/**
 * Minimal training-note recorder.
 *
 * Captures the MIC audio source (device capture chain incl. AGC) at 44.1 kHz mono
 * PCM16 and writes a WAV file per take. MIC was chosen over raw UNPROCESSED because
 * quiet sources (e.g. an unplugged electric) sit too close to the noise floor on
 * UNPROCESSED; MIC's front-end gave a measured ~+16 dB SNR gain. "mic" is still
 * written into the filename for continuity with the naming scheme.
 *
 * No ONNX / no pitch detection here on purpose: this app's only job is clean
 * recording with a level/clip meter so takes don't clip.
 *
 * Filename is built from structured fields so naming stays consistent across
 * recording devices:  guitar_device_source_tool_dynamics_pos[.wav] (with _2,
 * _3 ... appended on collision). Fill the fields BEFORE recording — they
 * describe the take you are about to play, persist between takes, and the
 * resulting name is shown live so you only change what differs from the last.
 */
public class MainActivity extends Activity {

    private static final int SAMPLE_RATE = 44100;
    private static final int CLIP_THRESHOLD = 32600; // |sample| at/above -> CLIP

    // Source is hard-coded to MIC; device is auto-appended (decision in
    // pesto-recording-protocol.md). A take is characterised by the guitar only —
    // plucking style / dynamics / position are left to natural variety across takes.
    private static final String PREFS = "recorder_fields";

    private EditText guitarEdit;
    private TextView nameText;     // live filename preview
    private TextView meterText;
    private TextView statusText;
    private TextView listText;     // recordings made so far, newest first
    private Button recordButton;
    private View meterBar;

    private final Handler ui = new Handler(Looper.getMainLooper());
    private Thread audioThread;
    private SharedPreferences prefs;

    private volatile boolean running = false;     // audio thread alive
    private volatile boolean recordRequested = false;
    private volatile boolean stopRequested = false;
    private volatile String pendingLabel = "note";
    private volatile int requestedSource = MediaRecorder.AudioSource.MIC;

    // shared meter state (written on audio thread, read on UI thread)
    private volatile int lastPeak = 0;
    private volatile boolean lastClipped = false;
    private volatile boolean isRecording = false;
    private volatile boolean fieldsValid = false;
    private volatile String lastFileName = "";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        // Keep the screen awake while the recorder is in focus so a long take
        // doesn't get cut by the display timeout.
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);

        prefs = getSharedPreferences(PREFS, MODE_PRIVATE);

        ScrollView scroller = new ScrollView(this);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = dp(20);
        root.setPadding(pad, pad, pad, pad);
        scroller.addView(root);

        TextView title = new TextView(this);
        title.setText("PESTO Recorder — MIC · 44.1 kHz mono");
        title.setTextSize(16);
        root.addView(title);

        TextView help = new TextView(this);
        help.setText("Type the guitar name, then Record. Device and source are added to "
                + "the filename automatically. Just play — vary your plucking freely across "
                + "takes (style, dynamics, position); we want lots of natural variety.");
        help.setTextSize(13);
        help.setTextColor(0xFF555555);
        LinearLayout.LayoutParams helpLp = rowLp();
        helpLp.topMargin = dp(8);
        root.addView(help, helpLp);

        // --- label field (guitar only) ---
        guitarEdit = makeEdit("guitar, e.g. schecter / martin");
        root.addView(labeledRow("Guitar", guitarEdit));
        guitarEdit.setText(prefs.getString("guitar", ""));

        // --- live filename preview ---
        TextView nameCaption = new TextView(this);
        nameCaption.setText("File name (next take):");
        nameCaption.setTextSize(13);
        nameCaption.setTextColor(0xFF555555);
        LinearLayout.LayoutParams ncLp = rowLp();
        ncLp.topMargin = dp(22);
        root.addView(nameCaption, ncLp);

        nameText = new TextView(this);
        nameText.setTextSize(18);
        nameText.setTypeface(android.graphics.Typeface.MONOSPACE);
        root.addView(nameText, rowLp());

        // --- level meter ---
        meterText = new TextView(this);
        meterText.setText("peak: —");
        meterText.setTextSize(15);
        LinearLayout.LayoutParams mtLp = rowLp();
        mtLp.topMargin = dp(22);
        root.addView(meterText, mtLp);

        LinearLayout barTrack = new LinearLayout(this);
        barTrack.setBackgroundColor(0xFFE0E0E0);
        LinearLayout.LayoutParams trackLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(28));
        trackLp.topMargin = dp(8);
        root.addView(barTrack, trackLp);

        meterBar = new View(this);
        meterBar.setBackgroundColor(0xFF4CAF50);
        barTrack.addView(meterBar, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT));

        recordButton = new Button(this);
        recordButton.setText("Record");
        recordButton.setTextSize(18);
        LinearLayout.LayoutParams btLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(64));
        btLp.topMargin = dp(24);
        root.addView(recordButton, btLp);

        statusText = new TextView(this);
        statusText.setText("idle");
        statusText.setTextSize(14);
        LinearLayout.LayoutParams stLp = rowLp();
        stLp.topMargin = dp(16);
        root.addView(statusText, stLp);

        // --- recordings made so far (newest first) ---
        TextView listCaption = new TextView(this);
        listCaption.setText("Recordings (newest first):");
        listCaption.setTextSize(13);
        listCaption.setTextColor(0xFF555555);
        LinearLayout.LayoutParams lcLp = rowLp();
        lcLp.topMargin = dp(24);
        root.addView(listCaption, lcLp);

        listText = new TextView(this);
        listText.setTextSize(13);
        listText.setTypeface(android.graphics.Typeface.MONOSPACE);
        listText.setTextColor(0xFF333333);
        root.addView(listText, rowLp());

        setContentView(scroller);

        // wire up live preview + persistence on guitar-name change
        guitarEdit.addTextChangedListener(new TextWatcher() {
            public void beforeTextChanged(CharSequence s, int a, int b, int c) {}
            public void onTextChanged(CharSequence s, int a, int b, int c) {}
            public void afterTextChanged(Editable s) { onFieldsChanged(); }
        });
        onFieldsChanged();
        refreshList();

        recordButton.setOnClickListener(v -> {
            if (!isRecording) {
                if (!fieldsValid) return;
                pendingLabel = currentBaseName();
                recordRequested = true;
            } else {
                stopRequested = true;
            }
        });

        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 1);
        } else {
            startAudio();
        }

        ui.post(meterPump);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions,
                                           int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            startAudio();
        } else {
            statusText.setText("RECORD_AUDIO permission denied");
        }
    }

    // Recompute the filename preview, validity, and persist the guitar name.
    private void onFieldsChanged() {
        fieldsValid = !sanitize(guitarEdit.getText().toString(), "").isEmpty();

        if (fieldsValid) {
            nameText.setText("→ " + currentBaseName() + ".wav");
            nameText.setTextColor(0xFF1565C0);
        } else {
            nameText.setText("enter a Guitar name to enable recording");
            nameText.setTextColor(Color.RED);
        }

        prefs.edit().putString("guitar", guitarEdit.getText().toString()).apply();
    }

    // <guitar>_<device>_mic — device is the phone model, source is fixed to mic.
    // Repeat takes of the same guitar get _2, _3 … via nextFile().
    private String currentBaseName() {
        String guitar = sanitize(guitarEdit.getText().toString(), "guitar");
        String device = defaultDevice();
        if (device.isEmpty()) device = "device";
        return guitar + "_" + device + "_mic";
    }

    private final Runnable meterPump = new Runnable() {
        boolean wasRecording = false;
        @Override
        public void run() {
            int peak = lastPeak;
            double dbfs = peak > 0 ? 20.0 * Math.log10(peak / 32768.0) : -120.0;
            String tag = lastClipped ? "  CLIP" : "";
            meterText.setText(String.format(Locale.US, "peak: %.1f dBFS%s", dbfs, tag));
            meterText.setTextColor(lastClipped ? Color.RED : Color.BLACK);

            // bar width: map -60..0 dBFS to 0..1 of track width
            View track = (View) meterBar.getParent();
            int trackW = track.getWidth();
            double frac = Math.max(0.0, Math.min(1.0, (dbfs + 60.0) / 60.0));
            ViewGroup.LayoutParams lp = meterBar.getLayoutParams();
            lp.width = (int) (trackW * frac);
            meterBar.setLayoutParams(lp);
            meterBar.setBackgroundColor(lastClipped ? 0xFFF44336 : 0xFF4CAF50);

            recordButton.setEnabled(isRecording || fieldsValid);
            if (isRecording) {
                recordButton.setText("Stop");
                statusText.setText("REC → " + lastFileName);
            } else {
                recordButton.setText("Record");
                if (!lastFileName.isEmpty()) {
                    statusText.setText("saved: " + lastFileName);
                }
            }
            if (wasRecording && !isRecording) refreshList(); // a take just finished
            wasRecording = isRecording;
            ui.postDelayed(this, 66); // ~15 Hz
        }
    };

    private void startAudio() {
        if (running) return;
        running = true;
        audioThread = new Thread(this::audioLoop, "rec-audio");
        audioThread.start();
    }

    private void audioLoop() {
        int minBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        int bufBytes = Math.max(minBuf, SAMPLE_RATE * 2 / 2); // ~0.5 s headroom
        short[] buf = new short[2048];

        // Outer loop: (re)open the recorder whenever the source changes while idle.
        while (running) {
            int activeSrc = requestedSource;
            AudioRecord recorder;
            try {
                recorder = new AudioRecord(activeSrc, SAMPLE_RATE,
                        AudioFormat.CHANNEL_IN_MONO,
                        AudioFormat.ENCODING_PCM_16BIT, bufBytes);
            } catch (SecurityException e) {
                running = false;
                return;
            }
            if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
                recorder.release();
                running = false;
                return;
            }
            recorder.startRecording();

            RandomAccessFile out = null;
            long dataLen = 0;

            while (running) {
                // honour a source change only when not mid-take
                if (requestedSource != activeSrc && out == null) break;

                int n = recorder.read(buf, 0, buf.length);
                if (n <= 0) continue;

                int peak = 0;
                for (int i = 0; i < n; i++) {
                    int a = Math.abs(buf[i]);
                    if (a > peak) peak = a;
                }
                lastPeak = peak;
                lastClipped = peak >= CLIP_THRESHOLD;

                if (recordRequested && out == null) {
                    recordRequested = false;
                    try {
                        File f = nextFile(pendingLabel);
                        out = openWav(f);
                        dataLen = 0;
                        lastFileName = f.getName();
                        isRecording = true;
                    } catch (IOException e) {
                        out = null;
                        isRecording = false;
                    }
                }

                if (out != null) {
                    try {
                        out.write(shortsToLE(buf, n));
                        dataLen += (long) n * 2;
                    } catch (IOException ignored) {
                    }
                }

                if (stopRequested && out != null) {
                    stopRequested = false;
                    try {
                        patchWavHeader(out, dataLen);
                        out.close();
                    } catch (IOException ignored) {
                    }
                    out = null;
                    isRecording = false;
                }
            }

            // finalise an in-flight take if the thread is stopping
            if (out != null) {
                try {
                    patchWavHeader(out, dataLen);
                    out.close();
                } catch (IOException ignored) {
                }
                isRecording = false;
            }
            recorder.stop();
            recorder.release();
        }
    }

    // <base>.wav, or <base>_2.wav / _3.wav ... if that name already exists.
    private File nextFile(String label) {
        File dir = new File(getExternalFilesDir(null), "recordings");
        if (!dir.exists()) dir.mkdirs();
        File f = new File(dir, label + ".wav");
        int i = 2;
        while (f.exists()) {
            f = new File(dir, label + "_" + i + ".wav");
            i++;
        }
        return f;
    }

    private RandomAccessFile openWav(File f) throws IOException {
        RandomAccessFile raf = new RandomAccessFile(f, "rw");
        raf.setLength(0);
        raf.write(wavHeader(0)); // placeholder, patched on stop
        return raf;
    }

    // List the recordings saved so far, newest first, into listText.
    private void refreshList() {
        if (listText == null) return;
        File dir = new File(getExternalFilesDir(null), "recordings");
        File[] files = dir.exists()
                ? dir.listFiles((d, name) -> name.toLowerCase(Locale.US).endsWith(".wav"))
                : null;
        if (files == null || files.length == 0) {
            listText.setText("(none yet)");
            return;
        }
        java.util.Arrays.sort(files, (a, b) -> Long.compare(b.lastModified(), a.lastModified()));
        StringBuilder sb = new StringBuilder();
        int max = Math.min(files.length, 40);
        for (int i = 0; i < max; i++) {
            sb.append(files[i].getName()).append('\n');
        }
        if (files.length > max) {
            sb.append("… +").append(files.length - max).append(" more");
        }
        listText.setText(sb.toString().trim());
    }

    @Override
    protected void onResume() {
        super.onResume();
        refreshList();
    }

    // 44-byte canonical WAV header for PCM16 mono @ SAMPLE_RATE.
    private byte[] wavHeader(long dataLen) {
        long byteRate = (long) SAMPLE_RATE * 2; // mono * 16-bit
        ByteBuffer b = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
        b.put("RIFF".getBytes());
        b.putInt((int) (36 + dataLen));
        b.put("WAVE".getBytes());
        b.put("fmt ".getBytes());
        b.putInt(16);          // subchunk1 size
        b.putShort((short) 1); // PCM
        b.putShort((short) 1); // mono
        b.putInt(SAMPLE_RATE);
        b.putInt((int) byteRate);
        b.putShort((short) 2); // block align
        b.putShort((short) 16); // bits per sample
        b.put("data".getBytes());
        b.putInt((int) dataLen);
        return b.array();
    }

    private void patchWavHeader(RandomAccessFile raf, long dataLen) throws IOException {
        raf.seek(4);
        raf.write(leInt((int) (36 + dataLen)));
        raf.seek(40);
        raf.write(leInt((int) dataLen));
        raf.seek(raf.length());
    }

    private static byte[] leInt(int v) {
        return ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putInt(v).array();
    }

    private static byte[] shortsToLE(short[] src, int n) {
        ByteBuffer b = ByteBuffer.allocate(n * 2).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) b.putShort(src[i]);
        return b.array();
    }

    private static String sanitize(String s, String fallback) {
        if (s == null) return fallback;
        String t = s.trim().replaceAll("[^A-Za-z0-9.-]+", "_");
        t = t.replaceAll("^_+|_+$", "");
        return t.isEmpty() ? fallback : t;
    }

    // ---- small UI helpers ----

    private EditText makeEdit(String hint) {
        EditText e = new EditText(this);
        e.setHint(hint);
        e.setSingleLine(true);
        e.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS);
        return e;
    }

    private LinearLayout labeledRow(String label, View field) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        TextView l = new TextView(this);
        l.setText(label);
        l.setTextSize(15);
        l.setWidth(dp(96));
        row.addView(l);
        row.addView(field, new LinearLayout.LayoutParams(0,
                ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        LinearLayout.LayoutParams lp = rowLp();
        lp.topMargin = dp(10);
        row.setLayoutParams(lp);
        return row;
    }

    private LinearLayout.LayoutParams rowLp() {
        return new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
    }

    private static String defaultDevice() {
        String d = Build.DEVICE;
        return d == null ? "" : d.replaceAll("[^A-Za-z0-9.-]+", "_");
    }

    private int dp(int v) {
        return (int) (v * getResources().getDisplayMetrics().density);
    }

    @Override
    protected void onDestroy() {
        running = false;
        ui.removeCallbacks(meterPump);
        super.onDestroy();
    }
}
