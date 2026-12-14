"""Flask web application for pest detection system."""
import os
import sys
import io
import uuid
from functools import wraps

# Add GUI source to path so we can reuse classifier, database, pest_advisor
GUI_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "GUI"))
sys.path.insert(0, GUI_DIR)

from flask import Flask, render_template, request, jsonify, session, redirect, url_for, send_file
from werkzeug.utils import secure_filename
from PIL import Image

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "pest-detection-rice-field-2026")

# ── Model paths ──
BASE = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODEL_PATH = os.path.join(BASE, "models", "best_fp16.tflite")
CLASS_NAMES_PATH = os.path.join(GUI_DIR, "resources", "class_names_zh.txt")
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Load classifier once ──
_classifier = None

def get_classifier():
    global _classifier
    if _classifier is None:
        from classifier import PestClassifier
        _classifier = PestClassifier(MODEL_PATH, CLASS_NAMES_PATH)
    return _classifier

# ── Auth decorator ──

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            if request.is_json:
                return jsonify({"error": "未登录"}), 401
            return redirect(url_for("login_page"))
        return f(*args, **kwargs)
    return decorated

# ═══════════════════════════════════════════════════════════════
# PAGE ROUTES
# ═══════════════════════════════════════════════════════════════

@app.route("/login")
def login_page():
    if "user" in session:
        return redirect(url_for("index"))
    return render_template("login.html")

@app.route("/")
@login_required
def index():
    return render_template("index.html", user=session["user"])

@app.route("/history")
@login_required
def history_page():
    return render_template("history.html", user=session["user"])

# ═══════════════════════════════════════════════════════════════
# AUTH API
# ═══════════════════════════════════════════════════════════════

@app.route("/api/login", methods=["POST"])
def api_login():
    data = request.get_json()
    if not data:
        return jsonify({"error": "请提供用户名和密码"}), 400
    username = data.get("username", "").strip()
    password = data.get("password", "")
    if not username or not password:
        return jsonify({"error": "用户名和密码不能为空"}), 400

    from database import init_db, verify_user
    init_db()
    user = verify_user(username, password)
    if user is None:
        return jsonify({"error": "用户名不存在或密码错误"}), 401

    session["user"] = username
    return jsonify({"ok": True, "username": username})

@app.route("/api/register", methods=["POST"])
def api_register():
    data = request.get_json()
    if not data:
        return jsonify({"error": "请提供注册信息"}), 400
    username = data.get("username", "").strip()
    password = data.get("password", "")
    confirm = data.get("confirm", "")

    if len(username) < 2 or len(username) > 20:
        return jsonify({"error": "用户名长度应为2-20个字符"}), 400
    if len(password) < 6:
        return jsonify({"error": "密码长度至少为6位"}), 400
    if password != confirm:
        return jsonify({"error": "两次输入的密码不一致"}), 400

    from database import init_db, create_user
    init_db()
    ok = create_user(username, password)
    if not ok:
        return jsonify({"error": "该用户名已被注册"}), 409

    return jsonify({"ok": True, "message": "注册成功"})

@app.route("/api/logout", methods=["POST"])
def api_logout():
    session.pop("user", None)
    return jsonify({"ok": True})

@app.route("/api/user")
@login_required
def api_user():
    return jsonify({"username": session["user"]})

# ═══════════════════════════════════════════════════════════════
# CLASSIFICATION API
# ═══════════════════════════════════════════════════════════════

@app.route("/api/classify", methods=["POST"])
@login_required
def api_classify():
    if "image" not in request.files:
        return jsonify({"error": "未上传图片"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "未选择文件"}), 400

    try:
        img = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "无法读取图片，请确认文件格式正确"}), 400

    threshold = float(request.form.get("threshold", 0.60))

    try:
        clf = get_classifier()
        top3 = clf.classify(img)
    except Exception as e:
        return jsonify({"error": f"识别失败：{e}"}), 500

    # Save to history if above threshold
    if top3[0][1] >= threshold:
        filename = f"{uuid.uuid4().hex}.jpg"
        save_path = os.path.join(UPLOAD_DIR, filename)
        img.save(save_path)
        from database import init_db, insert
        init_db()
        insert(save_path, top3, "Web端")

    return jsonify({
        "ok": True,
        "results": [{"name": n, "confidence": round(c, 4)} for n, c in top3],
        "below_threshold": top3[0][1] < threshold,
    })

@app.route("/api/classify-batch", methods=["POST"])
@login_required
def api_classify_batch():
    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "未上传图片"}), 400

    threshold = float(request.form.get("threshold", 0.60))
    clf = get_classifier()
    results = []

    for file in files[:50]:  # limit batch to 50
        try:
            img = Image.open(file.stream).convert("RGB")
            top3 = clf.classify(img)
            results.append({
                "filename": file.filename,
                "results": [{"name": n, "confidence": round(c, 4)} for n, c in top3],
                "below_threshold": top3[0][1] < threshold,
            })
            if top3[0][1] >= threshold:
                filename = f"{uuid.uuid4().hex}.jpg"
                img.save(os.path.join(UPLOAD_DIR, filename))
                from database import init_db, insert
                init_db()
                insert(os.path.join(UPLOAD_DIR, filename), top3, "Web批量")
        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})

    return jsonify({"ok": True, "results": results})

# ═══════════════════════════════════════════════════════════════
# HISTORY API
# ═══════════════════════════════════════════════════════════════

@app.route("/api/history", methods=["GET"])
@login_required
def api_history():
    from database import init_db, query
    init_db()
    date_from = request.args.get("date_from")
    date_to = request.args.get("date_to")
    pest_name = request.args.get("pest_name")
    limit = int(request.args.get("limit", 500))

    records = query(date_from=date_from, date_to=date_to,
                    pest_name=pest_name, limit=limit)
    result = []
    for r in records:
        result.append({
            "id": r["id"],
            "image_path": r["image_path"],
            "top1_name": r["top1_name"],
            "top1_conf": round(r["top1_conf"], 4),
            "top3_json": r["top3_json"],
            "timestamp": r["timestamp"],
            "source": r["source"],
        })
    return jsonify({"ok": True, "records": result})

@app.route("/api/history/<int:record_id>", methods=["DELETE"])
@login_required
def api_delete_history(record_id):
    from database import delete
    delete(record_id)
    return jsonify({"ok": True})

@app.route("/api/history", methods=["DELETE"])
@login_required
def api_clear_history():
    from database import delete_all
    delete_all()
    return jsonify({"ok": True})

@app.route("/api/history/csv", methods=["GET"])
@login_required
def api_history_csv():
    from database import init_db, query, export_csv
    init_db()
    records = query(limit=100000)
    csv_path = os.path.join(UPLOAD_DIR, "pest_history.csv")
    export_csv(csv_path, records)
    return send_file(csv_path, as_attachment=True,
                     download_name="pest_history.csv",
                     mimetype="text/csv")

# ═══════════════════════════════════════════════════════════════
# ADVICE API
# ═══════════════════════════════════════════════════════════════

@app.route("/api/advice/<name>")
@login_required
def api_advice(name):
    from pest_advisor import get_advice
    advice = get_advice(name)
    return jsonify({"ok": True, "advice": advice})

@app.route("/api/analysis")
@login_required
def api_analysis():
    """Return aggregated pest statistics for chart rendering."""
    from database import init_db, query
    from collections import Counter
    init_db()
    records = query(limit=100000)
    counter = Counter()
    for r in records:
        counter[r["top1_name"]] += 1
    total = sum(counter.values())
    data = [{"name": n, "count": c, "percent": round(c / total * 100, 1)}
            for n, c in counter.most_common()]
    return jsonify({"ok": True, "total": total, "kinds": len(counter), "data": data})


if __name__ == "__main__":
    print("=" * 50)
    print("  害虫识别系统 Web 版 — 稻田晨光")
    print(f"  模型: {MODEL_PATH}")
    print(f"  浏览器打开: http://localhost:5000")
    print("=" * 50)
    app.run(host="0.0.0.0", port=5000, debug=True)
