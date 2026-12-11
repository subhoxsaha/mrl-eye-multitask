# Android deployment with ONNX Runtime

The training/export pipeline produces `mrl_eye_multitask.onnx`. Copy it into:
`app/src/main/assets/mrl_eye_multitask.onnx`

Also copy `splits/label_maps.json` into assets so output indices can be mapped back to original dataset labels.

## Android integration outline
1. Capture a frame using CameraX.
2. Detect/locate the eye region (ML Kit face detection can provide face landmarks, but you still need an eye crop strategy; a dedicated eye detector is more reliable).
3. Crop the eye ROI, convert to grayscale, resize to 96x96.
4. Replicate grayscale into RGB channels.
5. Convert pixels to float32 in [0,1], NHWC-to-NCHW layout.
6. Run ONNX Runtime and apply softmax to each output tensor.
7. Display the eye_state result and confidence; optionally display auxiliary attributes.

## Gradle
Add the ONNX Runtime Android dependency using the current version from the ONNX Runtime documentation:
`implementation("com.microsoft.onnxruntime:onnxruntime-android:<version>")`

## Kotlin inference skeleton
```kotlin
val env = OrtEnvironment.getEnvironment()
val session = env.createSession(modelBytes)
val outputNames = listOf("gender", "glasses", "eye_state", "reflection", "lighting", "sensor")
OnnxTensor.createTensor(env, inputBuffer, longArrayOf(1, 3, 96, 96)).use { input ->
    session.run(mapOf("eye_image" to input)).use { result ->
        // Each result[name] is logits; apply softmax before interpreting confidence.
    }
}
```

Important: the ONNX model expects NCHW float32 values normalized to [0,1]. Do not feed raw camera bytes or ImageNet mean/std-normalized values. Ensure camera rotation, mirroring, crop order and resize behavior match training. Validate Android predictions against the Python ONNX Runtime output on the same image before release.
