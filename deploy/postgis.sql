-- TwinEarth-scale catalogue (PostGIS). SQLite Catalogue mirrors this shape.
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE twins (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    footprint   GEOMETRY(POLYGON, 4326) NOT NULL,
    centre      GEOMETRY(POINT, 4326) GENERATED ALWAYS AS
                (ST_Centroid(footprint)) STORED,
    psnr        REAL,
    ssim        REAL,
    lpips       REAL,
    captured_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    asset_uri   TEXT NOT NULL,          -- 3D Tiles tileset.json in object storage
    metadata    JSONB NOT NULL DEFAULT '{}'
);
CREATE INDEX twins_footprint_gix ON twins USING GIST (footprint);
CREATE INDEX twins_captured_idx  ON twins (captured_at DESC);

-- Example: latest twin intersecting a ward boundary with PSNR >= 26
-- SELECT * FROM twins
-- WHERE ST_Intersects(footprint, ST_GeomFromText('POLYGON((...))', 4326))
--   AND psnr >= 26 ORDER BY captured_at DESC LIMIT 1;
