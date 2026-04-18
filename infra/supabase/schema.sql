-- NEXUS persistence sketch (Supabase / Postgres). Adjust RLS for production.

create table if not exists pairs (
  id uuid primary key default gen_random_uuid(),
  symbol_a text not null,
  symbol_b text not null,
  cointegration_p numeric,
  hedge_ratio numeric,
  active boolean default true,
  created_at timestamptz default now()
);

create table if not exists spreads (
  id bigserial primary key,
  pair_id uuid references pairs(id),
  ts timestamptz not null,
  spread numeric not null,
  z_score numeric,
  regime text
);

create table if not exists trades (
  id uuid primary key default gen_random_uuid(),
  pair_id uuid references pairs(id),
  side text not null,
  qty numeric not null,
  price numeric,
  venue text default 'hyperliquid',
  agent_trace_id text,
  created_at timestamptz default now()
);

create table if not exists agent_traces (
  id text primary key,
  agent text not null,
  payload jsonb not null,
  parent_id text,
  created_at timestamptz default now()
);

create index if not exists idx_spreads_pair_ts on spreads (pair_id, ts desc);
create index if not exists idx_traces_created on agent_traces (created_at desc);
