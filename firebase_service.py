# firebase_service.py
import os, sys
import firebase_admin
from firebase_admin import credentials, db, firestore

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVICE_ACCOUNT_PATH = os.path.join(BASE_DIR, "serviceAccountKey.json")
DATABASE_URL = "https://website-9417f-default-rtdb.firebaseio.com/"

_app = None

def initialize_firebase():
    global _app
    if _app is None:
        cred = credentials.Certificate(SERVICE_ACCOUNT_PATH)
        _app = firebase_admin.initialize_app(cred, {"databaseURL": DATABASE_URL})
        print("[Firebase] python:", sys.executable)
        print("[Firebase] file  :", __file__)   
    return _app

def get_firestore():
    initialize_firebase()
    client = firestore.client(_app)           
    print("[Firestore] database=(default)")
    return client