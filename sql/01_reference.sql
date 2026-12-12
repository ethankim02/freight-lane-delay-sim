-- Reference tables: zip-prefix centroids and Brazilian state attributes.

-- Olist's geolocation table has several rows per zip prefix and a few points
-- far outside Brazil; keep points inside Brazil's bounding box and take the median.
CREATE OR REPLACE TABLE zip_centroids AS
SELECT geolocation_zip_code_prefix AS zip_prefix,
       median(geolocation_lat)     AS lat,
       median(geolocation_lng)     AS lng
FROM raw_geolocation
WHERE geolocation_lat BETWEEN -34 AND 5.5
  AND geolocation_lng BETWEEN -74 AND -34
GROUP BY 1;

CREATE OR REPLACE TABLE state_info AS
SELECT * FROM (VALUES
    ('AC', 'N',  'rio branco'),     ('AP', 'N',  'macapa'),        ('AM', 'N',  'manaus'),
    ('PA', 'N',  'belem'),          ('RO', 'N',  'porto velho'),   ('RR', 'N',  'boa vista'),
    ('TO', 'N',  'palmas'),
    ('AL', 'NE', 'maceio'),         ('BA', 'NE', 'salvador'),      ('CE', 'NE', 'fortaleza'),
    ('MA', 'NE', 'sao luis'),       ('PB', 'NE', 'joao pessoa'),   ('PE', 'NE', 'recife'),
    ('PI', 'NE', 'teresina'),       ('RN', 'NE', 'natal'),         ('SE', 'NE', 'aracaju'),
    ('DF', 'CO', 'brasilia'),       ('GO', 'CO', 'goiania'),       ('MT', 'CO', 'cuiaba'),
    ('MS', 'CO', 'campo grande'),
    ('ES', 'SE', 'vitoria'),        ('MG', 'SE', 'belo horizonte'),('RJ', 'SE', 'rio de janeiro'),
    ('SP', 'SE', 'sao paulo'),
    ('PR', 'S',  'curitiba'),       ('RS', 'S',  'porto alegre'),  ('SC', 'S',  'florianopolis')
) AS t(state, region, capital);
