from flask import Flask, render_template
from flask_cors import CORS
import os

from routes.simulation_routes import simulation_bp
from routes.uploads_routes import upload_bp
from routes.ml_routes import ml_bp

def create_app():
    app = Flask(__name__, template_folder="../templates", static_folder="../static", static_url_path="/static")
    CORS(app)

    app.config['UPLOAD_FOLDER'] = os.path.abspath("uploads")
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/atlas-simulador-3d")
    def atlas_simulador_3d():
        return render_template("atlas_simulador_3d.html")

    @app.get("/validacao-cientifica-integrada")
    def validacao_cientifica_integrada():
        return render_template("validacao_cientifica_integrada.html")

    # Registro das rotas HTTP da aplicação.
    app.register_blueprint(simulation_bp)
    app.register_blueprint(upload_bp)
    app.register_blueprint(ml_bp)

    return app


# Compatibilidade com os lançadores antigos mantidos como backup no projeto.
creat_app = create_app
