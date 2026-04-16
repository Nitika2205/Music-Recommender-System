import webbrowser
import pyttsx3
import speech_recognition as sr
import cv2
import random


# Say function to use pyttsx3 for speech
def say(word):
    engine = pyttsx3.init()
    engine.say(word)
    engine.runAndWait()


# Function to take audio command
def ta_command():
    rec = sr.Recognizer()
    with sr.Microphone() as source:
        print("Listening...")
        audio = rec.listen(source)
        try:
            print("Recognizing...")
            query = rec.recognize_google(audio, language="en-in")
            print(f"Anil said: {query}")
            return query.lower()
        except sr.UnknownValueError:
            print("Sorry, I didn't catch that. Please try again.")
            say("Sorry, I didn't catch that. Please try again.")
            return None
        except sr.RequestError:
            print("There was an error with the network connection.")
            say("There was an error with the network connection.")
            return None


# Function for post-verification activity
def running():
    say("Verification successful")
    print('David')
    say("Hello, I am David.")
    say("How can I help you?")

    def inf_looping():
        while True:
            query = ta_command()
            instance = PlayRandomMusic()
            if query:
                if "am sad" in query or "lonely" in query:
                    sad_f()
                elif "am happy" in query:
                    happy_f()
                elif "am tired" in query:
                    tired_f()
                elif "stop" in query or "you can go now " in query:
                    say("Have a nice day. Bye.")
                    exit()
            say("How else can I assist you?")

    inf_looping()


# Music lists
sad_music = [
    ["music", "https://open.spotify.com/track/7hDoxkN20lLb06zifzYnD2?si=7dd8c473bfd34f40"],
    ["music", "https://open.spotify.com/track/6E9UwSfT80age2xknoMS7Y?si=7b2b2236f72241bf"],
    ["music", "https://open.spotify.com/track/3HiobOOpSpMsi95WBKPBYk?si=f65a148d4b3f4a9d"],
    ["music", "https://open.spotify.com/track/1w3exvIgbRFV2ijf6qyWm8?si=fjb7_abYS76H3r7jTp8Pxg"],
    ["music", "https://open.spotify.com/track/1nHKI4L5pWrN5CUvW07nHP?si=-TzZPPnlS9GtHFNnrar7mg"],
    ["music", "https://open.spotify.com/track/32765xcLM1fd6wQIpkN9A0?si=RtWGqiuSTyyc14uYejk6lQ"],
    ["music", "https://open.spotify.com/track/3HiobOOpSpMsi95WBKPBYk?si=vQvTLyA5SoWbLkCHrzRjhg"],
    ["music", "https://open.spotify.com/track/2FCXQHugkoHE1K3tiDu8pu?si=jxLW4yNsQ9ajFYLBLHPwEA"],
    ["music", "https://open.spotify.com/track/2FCXQHugkoHE1K3tiDu8pu?si=Aa3WgFQPQbKAR5TsjIaQJw"]
]

happy = [
    ["https://open.spotify.com/track/6shPaz0rzOAGatiY6X6zLQ?si=74df4bc3bd834259"],
    ["https://open.spotify.com/track/6k3XXCE1ZzwevQlxf8dNaw?si=6111c97527734051"],
    ["https://open.spotify.com/track/7H3mfOvtPNA8YDF3EdKy0L?si=f3da42f5df8742d2"]
]

tired = [
    ["https://open.spotify.com/track/6EURN8o9oeXwBfy4lV6FeD?si=01f73689614642d6"],
    ["https://open.spotify.com/track/7KA5WcM7htYok538sAUpaa?si=5b7e824e1d914aaf"]
]


# Class to handle music playing
def tired_f():
    say("Playing your favorite tired music...")
    random_link = random.choice(tired)
    return webbrowser.open(random_link[0])


def happy_f():
    say("Playing your favorite happy music...")
    random_link = random.choice(happy)
    return webbrowser.open(random_link[0])


def sad_f():
    say("Playing your favorite sad music...")
    random_link = random.choice(sad_music)
    return webbrowser.open(random_link[1])


class PlayRandomMusic:
    pass


# Main function for face verification
if __name__ == "__main__":
    say("Please, see in camera for verification")

    # Load the trained model for face recognition
    recog = cv2.face.LBPHFaceRecognizer_create()
    recog.read('trainer/trainer.yml')

    casacade_path = "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(casacade_path)

    font = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX
    name = ["", "a"]  # List of names corresponding to IDs

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cam.set(3, 640)  # set video frame width
    cam.set(4, 480)  # set video frame height

    min_window_W = 0.1 * cam.get(3)
    min_window_H = 0.1 * cam.get(4)


    def face_rec():
        while True:
            ret, img = cam.read()
            converted_image = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                converted_image,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(int(min_window_W), int(min_window_H)),
            )

            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                id, accuracy = recog.predict(converted_image[y:y + h, x:x + w])

                if accuracy < 100:
                    id = name[id]
                    accuracy = "{0}%".format(round(100 - accuracy))
                    running()
                else:
                    id = "unknown"
                    say("Verification failed")
                    accuracy = "{0}%".format(round(100 - accuracy))

                cv2.putText(img, str(id), (x + 5, y - 5), font, 1, (255, 255, 255), 2)
                cv2.putText(img, str(accuracy), (x + 5, y + h - 5), font, 1, (255, 255, 0), 1)

            coo = cv2.waitKey(10) & 0xff


    face_rec()
    say("Thanks for using this program, have a good day.")
    cam.release()
    cv2.destroyAllWindows()
