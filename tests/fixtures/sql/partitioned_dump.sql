-- Partitioned tables as pg_dump and mysqldump write them (tests/sql_partitions.rs).
SET standard_conforming_strings = on;

CREATE TABLE public.customers (id integer PRIMARY KEY, name text NOT NULL);

-- Range-partitioned by a column; one range is itself partitioned by LIST.
CREATE TABLE public.events (id bigint NOT NULL, customer_id integer REFERENCES customers(id), created_at date NOT NULL, kind text) PARTITION BY RANGE (created_at);
CREATE TABLE public.events_2024 PARTITION OF public.events FOR VALUES FROM ('2024-01-01') TO ('2025-01-01') PARTITION BY LIST (kind);
CREATE TABLE public.events_2024_signup PARTITION OF public.events_2024 FOR VALUES IN ('signup');
CREATE TABLE public.events_2024_other PARTITION OF public.events_2024 DEFAULT;
CREATE TABLE public.events_2025 PARTITION OF public.events FOR VALUES FROM ('2025-01-01') TO ('2026-01-01');

-- pg_dump writes a partition as a plain table, then attaches it.
CREATE TABLE public.events_2026 (
    id bigint NOT NULL,
    customer_id integer,
    created_at date NOT NULL,
    kind text
);
ALTER TABLE ONLY public.events ATTACH PARTITION public.events_2026 FOR VALUES FROM ('2026-01-01') TO ('2027-01-01');

-- Hash-partitioned.
CREATE TABLE public.sessions (id integer NOT NULL, customer_id integer REFERENCES customers(id), token text) PARTITION BY HASH (customer_id);
CREATE TABLE public.sessions_p0 PARTITION OF public.sessions FOR VALUES WITH (MODULUS 2, REMAINDER 0);
CREATE TABLE public.sessions_p1 PARTITION OF public.sessions FOR VALUES WITH (MODULUS 2, REMAINDER 1);

-- MySQL: an expression key and the partitions listed inline.
CREATE TABLE orders (
  id int NOT NULL,
  customer_id int,
  created date NOT NULL,
  total decimal(10,2),
  PRIMARY KEY (id, created),
  FOREIGN KEY (customer_id) REFERENCES customers (id)
) PARTITION BY RANGE (YEAR(created)) (
  PARTITION p2024 VALUES LESS THAN (2025),
  PARTITION pmax VALUES LESS THAN MAXVALUE
);

INSERT INTO public.customers VALUES (1, 'Ann'), (2, 'Bo');
INSERT INTO public.events_2024 VALUES (10, 1, '2024-03-01', 'signup');
INSERT INTO public.events_2025 VALUES (11, 2, '2025-02-01', 'login');
COPY public.events_2024_other (id, customer_id, created_at, kind) FROM stdin;
12	1	2024-05-02	logout
\.
INSERT INTO public.events_2026 VALUES (13, 2, '2026-01-05', 'signup');
INSERT INTO public.sessions_p0 VALUES (100, 1, 'tok-a');
INSERT INTO public.sessions_p1 VALUES (101, 2, 'tok-b');
INSERT INTO orders VALUES (500, 1, '2024-06-01', 19.90);
