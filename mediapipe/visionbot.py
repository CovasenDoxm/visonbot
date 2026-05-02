import cv2
from ultralytics import YOLO

print("VisionBot démarré... Appuie sur Q pour quitter.")

# Charger le modèle IA (YOLOv8 léger)
model = YOLO("yolov8n.pt")

# Ouvrir la webcam
cam = cv2.VideoCapture(0)

# -----------------------------
# Set camera to 1080p (1920x1080)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
# -----------------------------

if not cam.isOpened():
    print("Erreur : caméra non détectée")
    exit()

while True:
    ret, frame = cam.read()
    if not ret:
        break

    # Détection des objets
    results = model(frame)

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = model.names[cls_id]

            # Rectangle vert autour de l’objet
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Texte avec nom et confiance
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # Affichage
    cv2.imshow("VisionBot 2.6.5", frame)

    # Quitter avec Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
