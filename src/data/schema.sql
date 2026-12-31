-- Internal mobility platform — relational schema (SQLite-compatible).
-- Timestamps are epoch seconds (UTC). All IDs are TEXT for portability.

CREATE TABLE IF NOT EXISTS competence (
    competence_id TEXT PRIMARY KEY,
    parent_id     TEXT REFERENCES competence(competence_id),
    name          TEXT NOT NULL,
    level         INTEGER NOT NULL,          -- 0 domain, 1 family, 2 leaf
    domain        TEXT
);

CREATE TABLE IF NOT EXISTS competence_link (
    competence_id TEXT NOT NULL REFERENCES competence(competence_id),
    related_id    TEXT NOT NULL REFERENCES competence(competence_id),
    relation      TEXT NOT NULL,             -- 'prereq' | 'complement'
    strength      REAL NOT NULL,
    PRIMARY KEY (competence_id, related_id, relation)
);

CREATE TABLE IF NOT EXISTS formation (
    formation_id          TEXT PRIMARY KEY,
    title                 TEXT NOT NULL,
    provider              TEXT,
    duration_h            INTEGER,
    level                 TEXT,
    target_competences    TEXT NOT NULL,     -- JSON {comp_id: level}
    prerequisites         TEXT NOT NULL,     -- JSON list
    popularity            REAL,
    created_at            TEXT
);

CREATE TABLE IF NOT EXISTS projet (
    projet_id             TEXT PRIMARY KEY,
    title                 TEXT NOT NULL,
    description           TEXT,
    required_competences  TEXT NOT NULL,     -- JSON {comp_id: required_level 1-5}
    status                TEXT DEFAULT 'ouvert',
    is_tremplin           INTEGER DEFAULT 0,
    team_size             INTEGER,
    start_date            TEXT,
    end_date              TEXT,
    segment_site          TEXT,
    popularity            REAL
);

CREATE TABLE IF NOT EXISTS collaborateur (
    collaborateur_id TEXT PRIMARY KEY,
    name             TEXT,
    site             TEXT,
    seniority_months INTEGER,
    gender_sim       TEXT,                   -- simulated, for fairness testing only
    skills_level     TEXT NOT NULL,          -- JSON {comp_id: level 0-5}
    created_at       TEXT
);

CREATE TABLE IF NOT EXISTS interaction (
    interaction_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    collaborateur_id TEXT NOT NULL,
    item_type        TEXT NOT NULL,          -- 'project' | 'formation'
    item_id          TEXT NOT NULL,
    event_type       TEXT NOT NULL,          -- view|click|application|
                                             -- formation_completion|assignment_*
    timestamp        INTEGER NOT NULL,
    position         INTEGER,
    propensity       REAL,                   -- logging-policy probability (OPE)
    reward           REAL,
    context          TEXT                    -- JSON {regime, relevance}
);
CREATE INDEX IF NOT EXISTS idx_inter_user_ts ON interaction(collaborateur_id, timestamp);
CREATE INDEX IF NOT EXISTS idx_inter_item ON interaction(item_type, item_id);

CREATE TABLE IF NOT EXISTS affectation (
    affectation_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    collaborateur_id TEXT NOT NULL,
    projet_id        TEXT,
    formation_id     TEXT,
    start_date       TEXT,
    outcome          TEXT                    -- 'success' | 'partial' | 'failure'
);
