"""AWS Lambda entrypoint wrapping the Scribe FastAPI app with Mangum."""

from mangum import Mangum

from docpedia_scribe.app import app

handler = Mangum(app, lifespan="off")
