"""TMDB Movie Intelligence — console launcher and Flask application entrypoint."""
if __name__ == "__main__":
    from tmdb.launcher import main
    raise SystemExit(main())
else:
    # Keep the conventional WSGI and test-client entrypoint.
    from tmdb.web import app
