package com.saint.pestotest;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import ai.onnxruntime.TensorInfo;

/**
 * Live PESTO pitch test with a mic-source selector and a record button.
 * - Selector switches the Android AudioSource (MIC vs less/un-processed paths) so
 *   you can hear/measure how the phone's capture DSP affects pitch tracking.
 * - Record writes ~10 s of the live mic to a WAV (named with the source) under the
 *   app's external files dir, to produce a recording per mode.
 *
 * Test harness only (PESTO is LGPL — not for shipping). The production equivalent of
 * the record button is wrapping PESTO behind IssueReportingPitchDetector; here we
 * just tee the captured PCM to a WAV, which is what we need to compare modes.
 */
public class MainActivity extends Activity {
    static final int SR = 44100;
    static final int CHUNK = 2205;        // ~50 ms hop (best CPU/latency tradeoff); matches bundled model
    static final float CONF = 0.5f;
    static final int REC_SECONDS = 10;
    static final String[] NOTE = {"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"};

    // Audio sources to offer: label -> MediaRecorder.AudioSource constant.
    static final String[] SRC_LABELS = {"MIC", "VOICE_REC", "UNPROC", "VOICE_COMM"};
    static final int[] SRC_VALUES = {
            MediaRecorder.AudioSource.MIC,
            MediaRecorder.AudioSource.VOICE_RECOGNITION,
            MediaRecorder.AudioSource.UNPROCESSED,
            MediaRecorder.AudioSource.VOICE_COMMUNICATION
    };

    private TextView pitchText, statusText, cpuText;
    private Button[] srcButtons;
    private Button recButton;
    private double rtMs = 0;   // smoothed per-frame inference time (ms)

    private OrtEnvironment env;
    private OrtSession sess;

    private volatile int source = MediaRecorder.AudioSource.MIC;
    private volatile String sourceLabel = "MIC";
    private volatile boolean running = false;
    private Thread audioThread;

    // recording control (touched cross-thread via volatile flags; buffer is audio-thread only)
    private volatile boolean recording = false;
    private volatile boolean recordRequested = false;

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(24, 24, 24, 24);

        pitchText = new TextView(this);
        pitchText.setTextSize(44);
        pitchText.setGravity(Gravity.CENTER);
        pitchText.setText("Grant mic permission…");
        root.addView(pitchText, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 3f));

        TextView srcLabel = new TextView(this);
        srcLabel.setText("Mic source:");
        root.addView(srcLabel);

        LinearLayout srcRow = new LinearLayout(this);
        srcRow.setOrientation(LinearLayout.HORIZONTAL);
        srcButtons = new Button[SRC_LABELS.length];
        for (int i = 0; i < SRC_LABELS.length; i++) {
            final int idx = i;
            Button bt = new Button(this);
            bt.setText(SRC_LABELS[i]);
            bt.setTextSize(11);
            bt.setOnClickListener(v -> selectSource(idx));
            srcButtons[i] = bt;
            srcRow.addView(bt, new LinearLayout.LayoutParams(0,
                    ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        }
        root.addView(srcRow);

        recButton = new Button(this);
        recButton.setText("● Record " + REC_SECONDS + "s");
        recButton.setOnClickListener(v -> toggleRecord());
        root.addView(recButton);

        cpuText = new TextView(this);
        cpuText.setTextSize(14);
        cpuText.setText("PESTO load: …");
        root.addView(cpuText);

        statusText = new TextView(this);
        statusText.setTextSize(12);
        statusText.setText("");
        root.addView(statusText);

        setContentView(root);

        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 1);
        } else {
            setup();
        }
    }

    @Override
    public void onRequestPermissionsResult(int rc, String[] perms, int[] res) {
        if (res.length > 0 && res[0] == PackageManager.PERMISSION_GRANTED) setup();
        else pitchText.setText("Mic permission denied.");
    }

    @Override
    protected void onDestroy() {
        running = false;
        super.onDestroy();
    }

    /** One-time ORT setup, then start audio on the default source. */
    private void setup() {
        new Thread(() -> {
            try {
                env = OrtEnvironment.getEnvironment();
                OrtSession.SessionOptions opts = new OrtSession.SessionOptions();
                opts.setIntraOpNumThreads(4);
                sess = env.createSession(readAsset("model.onnx"), opts);
            } catch (Exception e) {
                final String m = e.toString();
                runOnUiThread(() -> pitchText.setText("Model load error:\n" + m));
                return;
            }
            startAudio();
            runOnUiThread(this::highlightSource);
        }).start();
    }

    private void selectSource(int idx) {
        source = SRC_VALUES[idx];
        sourceLabel = SRC_LABELS[idx];
        highlightSource();
        startAudio();   // restart capture on the new source
    }

    private void highlightSource() {
        for (int i = 0; i < srcButtons.length; i++) {
            boolean active = SRC_VALUES[i] == source;
            srcButtons[i].setBackgroundColor(active ? Color.parseColor("#3F51B5") : Color.LTGRAY);
            srcButtons[i].setTextColor(active ? Color.WHITE : Color.BLACK);
        }
    }

    private void toggleRecord() {
        if (!running) return;
        if (!recording && !recordRequested) {
            recordRequested = true;                  // audio thread starts the buffer
            recButton.setText("■ Stop");
        } else {
            recording = false;                       // request stop (audio thread finalizes)
            recordRequested = false;
        }
    }

    /** (Re)start the capture thread on the current source. */
    private void startAudio() {
        running = false;
        Thread old = audioThread;
        if (old != null) {
            try { old.join(800); } catch (InterruptedException ignored) {}
        }
        running = true;
        final int src = source;
        final String lbl = sourceLabel;
        audioThread = new Thread(() -> audioLoop(src, lbl));
        audioThread.start();
    }

    private byte[] readAsset(String name) throws Exception {
        InputStream is = getAssets().open(name);
        ByteArrayOutputStream bo = new ByteArrayOutputStream();
        byte[] buf = new byte[8192];
        int n;
        while ((n = is.read(buf)) > 0) bo.write(buf, 0, n);
        is.close();
        return bo.toByteArray();
    }

    private void audioLoop(int src, String lbl) {
        AudioRecord rec = null;
        ByteArrayOutputStream recBuf = null;
        int recTarget = SR * REC_SECONDS, recCount = 0;
        try {
            int minBuf = AudioRecord.getMinBufferSize(SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
            rec = new AudioRecord(src, SR, AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT, Math.max(minBuf, CHUNK * 8));
            if (rec.getState() != AudioRecord.STATE_INITIALIZED) {
                runOnUiThread(() -> statusText.setText(lbl + " source not available on this device"));
                rec.release();
                return;
            }
            rec.startRecording();
            runOnUiThread(() -> statusText.setText("Source: " + lbl + "  ·  idle"));

            long[] cacheShape = ((TensorInfo) sess.getInputInfo().get("cache").getInfo()).getShape();
            float[] cache = new float[(int) cacheShape[1]];
            short[] in = new short[CHUNK];
            float[] frame = new float[CHUNK];
            int fp = 0;

            while (running) {
                int got = rec.read(in, 0, in.length);
                for (int i = 0; i < got; i++) {
                    if (recordRequested && !recording) {   // begin a recording
                        recBuf = new ByteArrayOutputStream();
                        recCount = 0;
                        recording = true;
                        recordRequested = false;
                    }
                    if (recording && recBuf != null) {
                        recBuf.write(in[i] & 0xff);
                        recBuf.write((in[i] >> 8) & 0xff);
                        if (++recCount >= recTarget) {
                            saveWav(recBuf.toByteArray(), lbl);
                            recBuf = null; recording = false;
                        }
                    }
                    frame[fp++] = in[i] / 32768f;
                    if (fp == CHUNK) {
                        infer(frame, cache, lbl);
                        fp = 0;
                    }
                }
                if (!recording && recBuf != null) {        // manual stop
                    saveWav(recBuf.toByteArray(), lbl);
                    recBuf = null;
                }
            }
        } catch (Exception e) {
            final String m = e.toString();
            runOnUiThread(() -> pitchText.setText("Error:\n" + m));
        } finally {
            try { if (rec != null) { rec.stop(); rec.release(); } } catch (Exception ignored) {}
        }
    }

    private void infer(float[] frame, float[] cache, String lbl) throws Exception {
        long t0 = System.nanoTime();
        OnnxTensor a = OnnxTensor.createTensor(env, FloatBuffer.wrap(frame), new long[]{1, CHUNK});
        OnnxTensor c = OnnxTensor.createTensor(env, FloatBuffer.wrap(cache), new long[]{1, cache.length});
        Map<String, OnnxTensor> ins = new HashMap<>();
        ins.put("audio", a);
        ins.put("cache", c);
        OrtSession.Result res = sess.run(ins);
        float pred = ((float[][]) res.get(0).getValue())[0][0];
        float conf = ((float[][]) res.get(1).getValue())[0][0];
        float[] cout = ((float[][]) res.get(4).getValue())[0];
        System.arraycopy(cout, 0, cache, 0, cache.length);
        res.close();
        a.close();
        c.close();

        double ms = (System.nanoTime() - t0) / 1e6;
        rtMs = rtMs == 0 ? ms : 0.9 * rtMs + 0.1 * ms;     // smoothed
        double frameMs = 1000.0 * CHUNK / SR;
        final String cpu = String.format(Locale.US,
                "PESTO: %.1f ms/frame · %d%% of frame budget (4 threads, %.0f ms hop)",
                rtMs, Math.round(rtMs / frameMs * 100), frameMs);

        final String out;
        if (conf >= CONF && pred > 0) {
            double hz = 440.0 * Math.pow(2.0, (pred - 69.0) / 12.0);
            int midi = Math.round(pred);
            double cents = (pred - midi) * 100.0;
            String nm = NOTE[((midi % 12) + 12) % 12] + (midi / 12 - 1);
            out = String.format(Locale.US, "%s\n%.1f Hz   %+.0f cents\nconf %.2f", nm, hz, cents, conf);
        } else {
            out = String.format(Locale.US, "—\n(conf %.2f)", conf);
        }
        final boolean rec = recording;
        runOnUiThread(() -> {
            pitchText.setText(out);
            cpuText.setText(cpu);
            if (rec) statusText.setText("● REC (" + lbl + ")…");
        });
    }

    /** Write 16-bit mono PCM to a .wav under getExternalFilesDir, named by source. */
    private void saveWav(byte[] pcm, String lbl) {
        try {
            File dir = new File(getExternalFilesDir(null), "recordings");
            dir.mkdirs();
            String ts = new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(new Date());
            File f = new File(dir, "pesto_" + lbl + "_" + ts + ".wav");
            FileOutputStream fos = new FileOutputStream(f);
            fos.write(wavHeader(pcm.length));
            fos.write(pcm);
            fos.close();
            final String path = f.getAbsolutePath();
            runOnUiThread(() -> {
                statusText.setText("Saved: " + path);
                recButton.setText("● Record " + REC_SECONDS + "s");
            });
        } catch (Exception e) {
            final String m = e.toString();
            runOnUiThread(() -> statusText.setText("Save error: " + m));
        }
    }

    private byte[] wavHeader(int dataLen) {
        int total = 36 + dataLen;
        int byteRate = SR * 2;
        ByteBuffer bb = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
        bb.put("RIFF".getBytes()).putInt(total).put("WAVE".getBytes());
        bb.put("fmt ".getBytes()).putInt(16).putShort((short) 1).putShort((short) 1)
          .putInt(SR).putInt(byteRate).putShort((short) 2).putShort((short) 16);
        bb.put("data".getBytes()).putInt(dataLen);
        return bb.array();
    }
}
