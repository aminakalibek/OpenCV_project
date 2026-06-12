import cv2

# Бетті тануға арналған дайын модель
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Видеоны ашу
video = cv2.VideoCapture('sample.mp4')

# Видео ашылғанын тексеру
if not video.isOpened():
    print("Видео ашылмады!")
    exit()

while True:
    ret, frame = video.read()

    # Видео аяқталса
    if not ret:
        break

    # Сұр түске ауыстыру
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Беттерді іздеу
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5
    )

    # Төртбұрыш салу
    for (x, y, w, h) in faces:
        cv2.rectangle(
            frame,
            (x, y),
            (x + w, y + h),
            (255, 0, 0),
            2
        )

    # Кадрды көрсету
    cv2.imshow("Video Face Detection", frame)

    # q басылса шығу
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()