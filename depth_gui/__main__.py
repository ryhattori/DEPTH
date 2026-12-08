from .app import main

if __name__ == "__main__":       # the fits run in processes: each imports this module again
    raise SystemExit(main())
