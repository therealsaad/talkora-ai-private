"""Version-bound Hello and Me support, never student assessment."""
import os
from typing import Literal
import httpx
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field
from .grounded_coach import GroundedCoach, GroundedContext
from .runtime_config import ollama_model

# Exact mirrored support prompts from Talkor spoken-v2 hello-preview-prompts.json.
PROMPTS = {"spoken-v2-g01-l01-s01":{"question":"Say hello! Then say goodbye.","words":["hello","goodbye"],"model":"Hello! Goodbye!","hints":{"mr":"नमस्कार करा. मग निरोप घ्या.","hi":"नमस्ते कहो। फिर विदा लो।"}},"spoken-v2-g01-l01-s02":{"question":"What is your name? Use a pretend name.","words":["name"],"model":"My name is Sam.","hints":{"mr":"तुमचे नाव काय? काल्पनिक नाव वापरा.","hi":"तुम्हारा नाम क्या है? कोई काल्पनिक नाम बोलो।"}},"spoken-v2-g01-l01-s03":{"question":"Point to the teacher. Say teacher.","words":["boy","girl","teacher","friend"],"model":"Teacher.","hints":{"mr":"शिक्षक दाखवा. Teacher म्हणा.","hi":"शिक्षक की ओर इशारा करो। Teacher बोलो।"}},"spoken-v2-g01-l01-s04":{"question":"Find the book and bag. Say their names.","words":["school","book","bag"],"model":"Book. Bag.","hints":{"mr":"पुस्तक आणि दप्तर शोधा. इंग्रजीत नावे सांगा.","hi":"किताब और बस्ता ढूँढो। अंग्रेज़ी में नाम बोलो।"}},"spoken-v2-g01-l01-s05":{"question":"Hello! What do you say?","words":["hello","goodbye"],"model":"Hello!","hints":{"mr":"मी Hello म्हटले. तुम्ही काय म्हणाल?","hi":"मैंने Hello कहा। तुम क्या कहोगे?"}},"spoken-v2-g01-l01-s06":{"question":"Say hello. Tell me your name.","words":["name"],"model":"Hello! My name is Sam.","hints":{"mr":"Hello म्हणा. तुमचे नाव सांगा.","hi":"Hello कहो। अपना नाम बताओ।"}},"spoken-v2-g01-l01-s07":{"question":"Look at each picture. Say its name.","words":["book","bag","school"],"model":"Book. Bag. School.","hints":{"mr":"प्रत्येक चित्र पाहा. इंग्रजीत नाव सांगा.","hi":"हर चित्र देखो। अंग्रेज़ी में उसका नाम बोलो।"}},"spoken-v2-g01-l01-s08":{"question":"Say hello and tell me your name.","words":["hello","name"],"model":"Hello! I am Sam.","hints":{"mr":"Hello म्हणा आणि नाव सांगा.","hi":"Hello कहो और अपना नाम बताओ।"}},"spoken-v2-g01-l01-s09":{"question":"Hello! What is your name? Then say goodbye.","words":["hello","name","goodbye"],"model":"Hello! My name is Sam. Goodbye!","hints":{"mr":"Hello! नाव सांगा. मग निरोप घ्या.","hi":"Hello! नाम बताओ। फिर विदा लो।"}},"spoken-v2-g01-l01-s10":{"question":"You meet a new friend. What do you say?","words":["friend","hello"],"model":"Hello, friend!","hints":{"mr":"नवीन मित्र भेटला. काय म्हणाल?","hi":"एक नया दोस्त मिला। क्या कहोगे?"}},"spoken-v2-g01-l01-s11":{"question":"Say hello to your teacher. Name one school thing.","words":["teacher","school","book","bag"],"model":"Hello, teacher! This is my book.","hints":{"mr":"शिक्षकाला Hello म्हणा. शाळेतील एका वस्तूचे नाव सांगा.","hi":"शिक्षक को Hello कहो। स्कूल की एक चीज़ का नाम बोलो।"}},"spoken-v2-g01-l01-s14":{"question":"Say these words slowly and clearly.","words":["hello","goodbye","book","bag","school"],"model":"Hello. Goodbye. Book. Bag. School.","hints":{"mr":"हे शब्द हळू आणि स्पष्ट म्हणा.","hi":"ये शब्द धीरे और साफ़ बोलो।"}}}
SIGNALS = {"english_attempt": "The learner attempted the target English words.", "needs_support": "The learner needs help with the current English speaking task."}

class SpokenPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    sessionId: str = Field(pattern=r"^spoken-v2-g01-l01-s(?:0[1-9]|1[0-6])$")
    locale: Literal["en", "mr", "hi"]
    signal: Literal["english_attempt", "needs_support"]
    audience: Literal["staff", "published"] = "staff"
    release: Literal["spoken-v2-g01-l01-r1"] | None = None

def preview_context(req: SpokenPreviewRequest):
    p = PROMPTS.get(req.sessionId)
    if p is None:
        raise HTTPException(422, "SPOKEN_PREVIEW_SUPPORT_ONLY")
    return GroundedContext(version=1, grade=1,
        objectives=["Help the learner speak simple English: " + ", ".join(p["words"])],
        introduction=None, listeningInput=p["model"], question=p["question"],
        hints={"en":p["model"],"mr":p["hints"]["mr"],"hi":p["hints"]["hi"]},
        learner={"attempts":1,"supported":0,"independent":0},
        strategy="GUIDE" if req.signal=="english_attempt" else "RETEACH")

async def respond_preview(req: SpokenPreviewRequest):
    if (req.audience == "published") != (req.release == "spoken-v2-g01-l01-r1"):
        raise HTTPException(422, "SPOKEN_RELEASE_MISMATCH")
    flag = "TALKORA_SPOKEN_V2_QWEN_ENABLED" if req.audience == "published" else "TALKORA_SPOKEN_V2_STAFF_QWEN_ENABLED"
    if os.getenv(flag) != "true":
        raise HTTPException(403, "SPOKEN_PREVIEW_DISABLED")
    if len(os.getenv("TALKORA_SERVICE_KEY","")) < 32 or ollama_model() != "talkora-qwen:16k":
        raise HTTPException(503, "SPOKEN_PREVIEW_LOCAL_QWEN_REQUIRED")
    context=preview_context(req)
    try:
        message=await GroundedCoach().respond(context, req.locale, SIGNALS[req.signal])
    except (TimeoutError,httpx.HTTPError,ValueError,KeyError,TypeError,AttributeError):
        raise HTTPException(502,"SPOKEN_PREVIEW_COACH_UNAVAILABLE") from None
    return {"message":message,"activityComplete":False,"memoryUpdates":[],"shouldRetry":True}
