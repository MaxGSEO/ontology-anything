CREATE TABLE students (student_id TEXT PRIMARY KEY, name TEXT);
CREATE TABLE courses (course_id TEXT PRIMARY KEY, title TEXT);
CREATE TABLE enrollments (student_id TEXT REFERENCES students(student_id), course_id TEXT REFERENCES courses(course_id), grade TEXT, enrolled_on TEXT);
INSERT INTO students VALUES ('S1','Ann'),('S2','Bo');
INSERT INTO courses VALUES ('C1','Math'),('C2','Art');
INSERT INTO enrollments VALUES ('S1','C1','A','2026-03-01'),('S1','C2','B','2026-03-02'),('S2','C1','C','2026-03-02');
