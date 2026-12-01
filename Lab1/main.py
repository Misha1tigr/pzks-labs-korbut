import argparse
import sys

from analyzer import analyze
from report import format_report

SINGLE_TESTS = [
    "*a + nb -",
    "a ++ nb /* k -+/ g",
    "a^b$c - d#h + q%t + !b&(z|t)",
    "x + var1 + var_2 + _var_3 + var#4 + var!5 + 6var_ + $7 + ?8",
    "125 + 2nb - 0xAB * 0x0R + 0b010 * 0b20 + ABh * 0Rh + 010b*20b",
    "0.71/0.72.3 + .3 + 127.0.0.1*8. + 6.07ab - 9f.89hgt",
    ")a+b( -(g+h)(g-k))*()) + (-b(t-2*x*(5) + A[7][2-x]",
    "2(t) - f2(t) + g()/h(2, )*func(-t/q, f(4-t), -(x+2)*(y-2))",
]

GENERAL_TESTS = [
    "/a*b**c + m)*a*b + a*c - a*smn(j*k/m + m",
    '-cos(-&t))/(*(*f)(127.0.0.1, "/dev/null", (t==0)?4more_errors:b^2) - .5',
    "//(*0)- an*0p(a+b)-1.000.5//6(*f(-b, 1.8-0*(2-6) %1 + (++a)/(6x^2+4x-1) + d/dt*(smn(at+q)/(4cos(at)-ht^2)",
    "-(-5x((int*)exp())/t - 3.14.15k/(2x^2-5x-1)*y - A[N*(i++)+j]",
    "-(-exp(3et/4.0.2, 2i-1)/L + )((void*)*f()) + ((i++) + (++i/(i--))/k//) + 6.000.500.5",
    "**f(*k, -p+1, ))2.1.1 + 1.8q((-5x ++ i)",
    "/.1(2x^2-5x+7)-(-i)+ (j++)/0 - )(*f)(2, 7-x, )/q + send(-(2x+7)/A[j, i], 127.0.0.1 ) + )/",
    "*101*1#(t-q)(t+q)//dt - (int*)f(8t, -(k/h)A[i+6.]), exp(), ))(t-k*8.00.1/.0",
]


def run(expressions: list[str], color: bool, title: str = ""):
    if title:
        print(f"===== {title} =====\n")
    for n, expr in enumerate(expressions, 1):
        if title:
            print(f"--- Тест {n} ---")
        print(format_report(expr, analyze(expr), color), end="\n\n")


def main():
    parser = argparse.ArgumentParser(description="Лексичний та синтаксичний аналіз арифметичного виразу")
    parser.add_argument("expr", nargs="*", help="вирази для аналізу")
    parser.add_argument("--demo", action="store_true", help="прогнати тести з методички")
    parser.add_argument("--no-color", action="store_true", help="не підсвічувати помилки кольором")
    args = parser.parse_args()
    color = True#sys.stdout.isatty() and not args.no_color

    if args.demo:
        run(SINGLE_TESTS, color, "Одиночні тести")
        run(GENERAL_TESTS, color, "Загальні тести")
    elif args.expr:
        run(args.expr, color)
    else:
        while expr := input("Вираз (порожній рядок — вихід): "):
            run([expr], color)


if __name__ == "__main__":
    main()
