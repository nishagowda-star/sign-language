
import {
    FilesetResolver,
    HandLandmarker
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/vision_bundle.mjs";

// -------------------------------
// 1. GET WEBSITE ELEMENTS
// -------------------------------

const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");

const startBtn = document.getElementById("startCamera");
const stopBtn = document.getElementById("stopCamera");

const cameraStatus = document.getElementById("cameraStatus");
const cameraMessage = document.getElementById("cameraMessage");
const handStatus = document.getElementById("handStatus");

const prediction = document.getElementById("prediction");
const confidence = document.getElementById("confidence");
const outputText = document.getElementById("outputText");

const labelInput = document.getElementById("gestureLabel");
const trainBtn = document.getElementById("trainGesture");
const trainingStatus = document.getElementById("trainingStatus");

const progressBar = document.getElementById("progressBar");
const sampleProgress = document.getElementById("sampleProgress");
const gestureList = document.getElementById("gestureList");

// -------------------------------
// 2. APPLICATION VARIABLES
// -------------------------------

let handLandmarker = null;
let cameraStream = null;
let animationId = null;

let currentFeatures = null;
let lastVideoTime = -1;

let trainingSamples = JSON.parse(
    localStorage.getItem("islTrainingData") || "[]"
);

let isTraining = false;
let isCameraStarting = false;

let collectedSamples = [];
let stableLabel = "";
let stableFrames = 0;
let lastAddedTime = 0;
let lastRecognizedLabel = "";

const REQUIRED_SAMPLES = 20;

// -------------------------------
// 3. LOAD MEDIAPIPE MODEL
// -------------------------------

async function loadHandModel() {

    if (handLandmarker) {
        return;
    }

    handStatus.textContent = "Loading hand recognition model...";

    const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm"
    );

    handLandmarker = await HandLandmarker.createFromOptions(
        vision,
        {
            baseOptions: {
                modelAssetPath:
                    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
                delegate: "GPU"
            },

            runningMode: "VIDEO",
            numHands: 2,
            minHandDetectionConfidence: 0.5,
            minHandPresenceConfidence: 0.5,
            minTrackingConfidence: 0.5
        }
    );
}

// -------------------------------
// 4. START WEBCAM
// -------------------------------

startBtn.addEventListener("click", async () => {

    if (isCameraStarting || cameraStream) {
        return;
    }

    isCameraStarting = true;
    startBtn.disabled = true;

    try {

        if (!navigator.mediaDevices ||
            !navigator.mediaDevices.getUserMedia) {

            throw new Error(
                "Camera access is unavailable. Use localhost or HTTPS."
            );
        }

        await loadHandModel();

        cameraStream =
            await navigator.mediaDevices.getUserMedia({
                video: {
                    facingMode: "user",
                    width: { ideal: 640 },
                    height: { ideal: 480 }
                },
                audio: false
            });

        video.srcObject = cameraStream;

        await video.play();

        cameraMessage.style.display = "none";

        cameraStatus.textContent = "Camera Active";
        cameraStatus.classList.add("active");

        handStatus.textContent =
            "Camera is running. Show your hand.";

        lastVideoTime = -1;

        detectHands();

    } catch (error) {

        console.error(error);

        alert(
            "Unable to start camera or load recognition model.\n\n" +
            error.message +
            "\n\nCheck your internet and camera permissions."
        );

        stopCamera();

    } finally {

        isCameraStarting = false;
        startBtn.disabled = false;
    }
});

// -------------------------------
// 5. STOP WEBCAM
// -------------------------------

function stopCamera() {

    if (animationId) {
        cancelAnimationFrame(animationId);
        animationId = null;
    }

    if (cameraStream) {

        cameraStream.getTracks().forEach(track => {
            track.stop();
        });

        cameraStream = null;
    }

    video.srcObject = null;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    cameraMessage.style.display = "flex";

    cameraStatus.textContent = "Camera Off";
    cameraStatus.classList.remove("active");

    handStatus.textContent =
        "Camera stopped.";

    prediction.textContent = "--";
    confidence.textContent = "Waiting for gesture";

    currentFeatures = null;
    lastRecognizedLabel = "";
    stableLabel = "";
    stableFrames = 0;

}

stopBtn.addEventListener("click", stopCamera);

// -------------------------------
// 6. DETECT HANDS CONTINUOUSLY
// -------------------------------

function detectHands() {

    if (!cameraStream || !handLandmarker) {
        return;
    }

    if (video.readyState >= 2 &&
        video.currentTime !== lastVideoTime) {

        lastVideoTime = video.currentTime;

        const results = handLandmarker.detectForVideo(
            video,
            performance.now()
        );

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;

        ctx.clearRect(0, 0, canvas.width, canvas.height);

        currentFeatures = null;

        if (results.landmarks &&
            results.landmarks.length > 0) {

            drawHand(results.landmarks[0]);

            // This version uses one hand for classification.
            currentFeatures =
                normalizeLandmarks(results.landmarks[0]);

            handStatus.textContent =
                "Hand detected successfully!";

            recognizeGesture();

        } else {

            handStatus.textContent =
                "No hand detected. Show your hand clearly.";

            prediction.textContent = "--";
            confidence.textContent = "No hand found";

            stableLabel = "";
            stableFrames = 0;
            lastRecognizedLabel = "";
        }
    }

    animationId = requestAnimationFrame(detectHands);
}

// -------------------------------
// 7. DRAW HAND LANDMARKS
// -------------------------------

function drawHand(landmarks) {

    const connections = HandLandmarker.HAND_CONNECTIONS;

    ctx.lineWidth = 3;
    ctx.strokeStyle = "#40d6bc";

    connections.forEach(connection => {

        const start = landmarks[connection.start];
        const end = landmarks[connection.end];

        ctx.beginPath();

        ctx.moveTo(
            start.x * canvas.width,
            start.y * canvas.height
        );

        ctx.lineTo(
            end.x * canvas.width,
            end.y * canvas.height
        );

        ctx.stroke();
    });

    landmarks.forEach(point => {

        ctx.beginPath();

        ctx.arc(
            point.x * canvas.width,
            point.y * canvas.height,
            4,
            0,
            Math.PI * 2
        );

        ctx.fillStyle = "#ffffff";
        ctx.fill();

    });
}

// -------------------------------
// 8. NORMALIZE HAND LANDMARKS
// -------------------------------

function normalizeLandmarks(landmarks) {

    const wrist = landmarks[0];

    const relativePoints = landmarks.map(point => ([
        point.x - wrist.x,
        point.y - wrist.y,
        point.z - wrist.z
    ]));

    let scale = 0;

    relativePoints.forEach(point => {

        const distance = Math.sqrt(
            point[0] ** 2 +
            point[1] ** 2 +
            point[2] ** 2
        );

        scale = Math.max(scale, distance);
    });

    if (scale === 0) {
        return null;
    }

    return relativePoints.flat().map(value => value / scale);
}

// -------------------------------
// 9. RECORD TRAINING SAMPLES
// -------------------------------

trainBtn.addEventListener("click", async () => {

    const label = labelInput.value.trim().toUpperCase();

    if (!label) {
        alert("Please enter a gesture label first.");
        return;
    }

    if (!cameraStream) {
        alert("Please start your webcam first.");
        return;
    }

    if (isTraining) {
        return;
    }

    isTraining = true;
    collectedSamples = [];

    trainBtn.disabled = true;

    trainingStatus.textContent =
        "Recording samples. Hold your gesture steadily...";

    for (let i = 0; i < REQUIRED_SAMPLES; i++) {

        if (!cameraStream) {
            break;
        }

        if (currentFeatures) {

            collectedSamples.push({
                label: label,
                features: [...currentFeatures]
            });

        }

        const progress =
            collectedSamples.length / REQUIRED_SAMPLES * 100;

        progressBar.style.width = progress + "%";

        sampleProgress.textContent =
            collectedSamples.length + " / " +
            REQUIRED_SAMPLES + " samples";

        await new Promise(resolve => setTimeout(resolve, 150));
    }

    if (collectedSamples.length === REQUIRED_SAMPLES) {

        trainingSamples.push(...collectedSamples);

        saveTrainingData();

        trainingStatus.textContent =
            "Success! Gesture " + label + " has been trained.";

        labelInput.value = "";

    } else {

        trainingStatus.textContent =
            "Training incomplete. Keep your hand visible and try again.";

    }

    isTraining = false;
    trainBtn.disabled = false;

    updateGestureList();
});

// -------------------------------
// 10. SAVE TRAINING DATA
// -------------------------------

function saveTrainingData() {

    try {

        localStorage.setItem(
            "islTrainingData",
            JSON.stringify(trainingSamples)
        );

    } catch (error) {

        alert(
            "Browser storage is full. Export your data and remove old samples."
        );

        console.error(error);
    }
}

// -------------------------------
// 11. K-NEAREST NEIGHBOURS
// -------------------------------

function classifyGesture(features) {

    if (!features || trainingSamples.length === 0) {
        return null;
    }

    const distances = trainingSamples.map(sample => {

        let total = 0;

        for (let i = 0; i < features.length; i++) {

            const difference =
                features[i] - sample.features[i];

            total += difference * difference;
        }

        return {
            label: sample.label,
            distance: Math.sqrt(total / features.length)
        };

    });

    distances.sort((a, b) => a.distance - b.distance);

    const nearest = distances.slice(0, 5);

    if (!nearest.length || nearest[0].distance > 0.35) {
        return null;
    }

    const votes = {};

    nearest.forEach(item => {

        votes[item.label] =
            (votes[item.label] || 0) + 1;

    });

    const winner = Object.keys(votes).sort(
        (a, b) => votes[b] - votes[a]
    )[0];

    const matching = nearest.filter(
        item => item.label === winner
    );

    const averageDistance =
        matching.reduce(
            (sum, item) => sum + item.distance, 0
        ) / matching.length;

    const score = Math.max(
        0,
        Math.min(99, Math.round(
            100 * (1 - averageDistance / 0.35)
        ))
    );

    return {
        label: winner,
        score: score,
        votes: votes[winner]
    };
}

// -------------------------------
// 12. RECOGNIZE GESTURE
// -------------------------------

function recognizeGesture() {

    if (!currentFeatures || trainingSamples.length === 0) {

        if (trainingSamples.length === 0) {
            confidence.textContent =
                "Train your gestures first";
        }

        return;
    }

    const result = classifyGesture(currentFeatures);

    if (!result) {

        prediction.textContent = "?";
        confidence.textContent = "Unknown gesture";
        stableLabel = "";
        stableFrames = 0;

        return;
    }

    prediction.textContent = result.label;

    confidence.textContent =
        "Match score: " + result.score + "%";

    if (result.score < 45 || result.votes < 3) {
        stableLabel = "";
        stableFrames = 0;
        return;
    }

    if (stableLabel === result.label) {
        stableFrames++;
    } else {
        stableLabel = result.label;
        stableFrames = 1;
    }

    // Require a stable prediction before adding text.
    if (stableFrames >= 12) {

        const now = Date.now();

        if (
            now - lastAddedTime > 1800 &&
            lastRecognizedLabel !== result.label
        ) {

            addRecognizedText(result.label);

            lastAddedTime = now;
            lastRecognizedLabel = result.label;
        }
    }
}

// -------------------------------
// 13. ADD RECOGNIZED TEXT
// -------------------------------

function addRecognizedText(label) {

    outputText.value += label + " ";

}

// -------------------------------
// 14. TEXT EDITING BUTTONS
// -------------------------------

document.getElementById("addSpace").addEventListener(
    "click", () => {

        outputText.value += " ";

    }
);

document.getElementById("backspace").addEventListener(
    "click", () => {

        outputText.value =
            outputText.value.trimEnd().replace(/\S+$/, "");

    }
);

document.getElementById("clearText").addEventListener(
    "click", () => {

        outputText.value = "";

        lastRecognizedLabel = "";
        lastAddedTime = 0;

    }
);

// -------------------------------
// 15. TEXT TO SPEECH
// -------------------------------

document.getElementById("speakText").addEventListener(
    "click", () => {

        const message = outputText.value.trim();

        if (!message) {

            alert("No converted text available.");
            return;

        }

        if (!("speechSynthesis" in window)) {

            alert("Speech output is not supported in this browser.");
            return;

        }

        window.speechSynthesis.cancel();

        const speech = new SpeechSynthesisUtterance(message);

        speech.lang = "en-IN";
        speech.rate = 0.9;

        window.speechSynthesis.speak(speech);

    }
);

// -------------------------------
// 16. DISPLAY TRAINED GESTURES
// -------------------------------

function updateGestureList() {

    const counts = {};

    trainingSamples.forEach(sample => {

        counts[sample.label] =
            (counts[sample.label] || 0) + 1;

    });

    gestureList.innerHTML = "";

    const labels = Object.keys(counts).sort();

    if (labels.length === 0) {

        gestureList.textContent =
            "No gestures trained yet.";

        return;
    }

    labels.forEach(label => {

        const item = document.createElement("div");

        item.className = "gesture-item";

        item.textContent =
            label + " - " + counts[label] + " samples";

        gestureList.appendChild(item);

    });
}

// -------------------------------
// 17. DELETE TRAINING DATA
// -------------------------------

document.getElementById("deleteTraining").addEventListener(
    "click", () => {

        const confirmed = confirm(
            "Are you sure you want to delete all trained gestures?"
        );

        if (!confirmed) {
            return;
        }

        trainingSamples = [];

        localStorage.removeItem("islTrainingData");

        updateGestureList();

        prediction.textContent = "--";

        confidence.textContent =
            "Training data deleted";

        trainingStatus.textContent =
            "All training data has been removed.";

    }
);

// -------------------------------
// 18. EXPORT TRAINING DATA
// -------------------------------

document.getElementById("exportData").addEventListener(
    "click", () => {

        if (trainingSamples.length === 0) {

            alert("There is no training data to export.");
            return;

        }

        const file = new Blob(
            [JSON.stringify(trainingSamples, null, 2)],
            { type: "application/json" }
        );

        const url = URL.createObjectURL(file);

        const link = document.createElement("a");

        link.href = url;
        link.download = "ISL_training_data.json";

        link.click();

        URL.revokeObjectURL(url);

    }
);

// -------------------------------
// 19. INITIALIZE WEBSITE
// -------------------------------

updateGestureList();

console.log(
    "SignSpeak ISL Gesture Recognition System Loaded Successfully."
);
